"""Regression tests use fixtures and test doubles, never student classifiers."""

import hashlib
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from django.contrib.auth import get_user_model
from django.test import Client, SimpleTestCase, TestCase
from django.urls import reverse

from . import evaluation, inference
from .benchmark import BENCHMARK, BENCHMARK_SHA256, benchmark_rows, file_digest
from .features import (
    LANGUAGES,
    SEED,
    clean_message,
    normalize_counts,
    read_messages,
    split_messages,
    url_counts,
)


class PreprocessingTests(SimpleTestCase):
    def test_both_languages(self):
        self.assertEqual(clean_message(" MEET at 7 pm! ", "English"), "meet at pm")
        self.assertEqual(clean_message(" नमस्ते 42! ", "Hindi"), "नमस्ते 42!")
        with self.assertRaises(ValueError):
            clean_message("test", "German")

    def test_corpus_split_is_stable_and_disjoint_in_both_languages(self):
        rows = read_messages()
        train, holdout = split_messages(rows)
        self.assertEqual((len(rows), len(train), len(holdout)), (5572, 4050, 1013))
        self.assertEqual((train, holdout), split_messages(reversed(rows)))
        for col in range(2):
            left = {row[col] for row in train}
            right = {row[col] for row in holdout}
            self.assertTrue(left.isdisjoint(right))
            self.assertEqual(len(left) + len(right), len(train) + len(holdout))
        for data in (train, holdout):
            self.assertEqual({row[2] for row in data}, {0, 1})

    def test_transitive_duplicates_and_conflicts(self):
        rows = [
            {"text": a, "text_hi": b, "labels": c}
            for a, b, c in [
                ("a", "x", "ham"),
                ("a!", "y", "ham"),
                ("b", "y", "ham"),
                ("c", "z", "ham"),
                ("d", "u", "spam"),
                ("e", "v", "spam"),
            ]
        ]
        self.assertEqual(sum(map(len, split_messages(rows))), 4)
        rows[2]["labels"] = "spam"
        with self.assertRaises(ValueError):
            split_messages(rows)

    def test_original_url_feature_order_and_normalization(self):
        counts = url_counts("https://example.invalid/a?x=1#top")
        self.assertEqual(len(counts), 85)
        self.assertEqual(counts[::17], [33, 15, 2, 3, 3])
        self.assertEqual(counts[:17], [33, 1, 0, 3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
        self.assertAlmostEqual(sum(v * v for v in normalize_counts(counts)), 1)

    def test_invalid_urls(self):
        for value in (
            "",
            "missing-scheme",
            "https://",
            "https://example.invalid:bad",
            "https://[",
            "https://example.invalid/a b",
            "ftp://example.invalid",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                url_counts(value)

    def test_fixed_external_benchmark(self):
        self.assertEqual(file_digest(BENCHMARK), BENCHMARK_SHA256)
        features, labels = benchmark_rows()
        self.assertEqual((labels.count(0), labels.count(1)), (500, 500))
        self.assertTrue(all(len(row) == 85 for row in features))
        self.assertTrue(all(abs(sum(v * v for v in row) - 1) < 1e-10 for row in features))


class ModelTests(SimpleTestCase):
    @patch("Spamapp.inference.encoder")
    def test_train_then_score_separate_language_vectors(self, encoder):
        encoder.return_value.encode.side_effect = [[[1], [2]], [[3], [4]], [[5], [6]], [[7], [8]]]
        first, second = Mock(), Mock()
        first.predict.return_value = [0, 1]
        second.predict.return_value = [1, 0]
        factory = Mock(side_effect=[first, second])
        training = [("HI!", "नमस्ते", 0), ("win", "जीत", 1)]
        testing = [("call", "फ़ोन", 0), ("gift", "उपहार", 1)]
        models, results = evaluation.train_and_evaluate(training, testing, factory)
        self.assertEqual(models, [first, second])
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(factory.call_args[1]["random_state"], SEED)
        self.assertEqual(encoder.return_value.encode.call_args_list[0][0][0], ["hi", "win"])
        self.assertEqual(encoder.return_value.encode.call_args_list[2][0][0], ["नमस्ते", "जीत"])
        for i, model in enumerate(models):
            self.assertEqual([c[0] for c in model.method_calls], ["fit", "predict"])
            self.assertEqual(model.fit.call_args[0][0].tolist(), [[1 + 4 * i], [2 + 4 * i]])
            self.assertEqual(model.predict.call_args[0][0].tolist(), [[3 + 4 * i], [4 + 4 * i]])
        self.assertEqual(results[0]["matrix"], [[1, 0], [0, 1]])
        self.assertEqual(results[1]["matrix"], [[0, 1], [1, 0]])

    @patch("Spamapp.inference.encoder")
    @patch("Spamapp.inference.classifier")
    def test_message_routing(self, classifier, encoder):
        encoder.return_value.encode.return_value = [[1.0]]
        models = [Mock(), Mock()]
        classifier.return_value = models
        for i, language in enumerate(LANGUAGES):
            models[i].predict.return_value = [i]
            self.assertEqual(inference.classify_sms("hello", language), ("HAM", "SPAM")[i])

    @patch("Spamapp.inference.pickle.loads")
    def test_no_unverified_deserialization(self, loads):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "xgb.txt").write_bytes(b"test")
            for digest in ("", "0" * 64):
                with self.assertRaises(inference.ModelUnavailable):
                    inference._load("url", path, digest)
            loads.assert_not_called()
            loads.return_value.n_features_in_ = 84
            with self.assertRaises(inference.ModelUnavailable):
                inference._load("url", path, hashlib.sha256(b"test").hexdigest())

    def test_reject_unusable_model_output(self):
        for output in ([], [2], [[1]]):
            model = Mock()
            model.predict.return_value = output
            with self.assertRaises(inference.ModelUnavailable):
                inference.predict(model, [[1.0]])

    @patch("Spamapp.evaluation.classifier")
    def test_external_evaluation_uses_only_url_classifier(self, classifier):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, CLASSIFIER_DIR=tmp, URL_MODEL_SHA256="a" * 64
        ):
            classifier.return_value.predict.return_value = [0] * 1000
            result = evaluation.evaluate_url()
            classifier.assert_called_once_with("url")
            self.assertEqual(result["matrix"], [[500, 0], [500, 0]])
            self.assertEqual(evaluation.reports("url")[0]["count"], 1000)
            self.assertEqual(evaluation.reports("sms"), [])
            with patch.dict(os.environ, URL_MODEL_SHA256="b" * 64):
                self.assertEqual(evaluation.reports("url"), [])


class ApplicationTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.password = os.urandom(24).hex()
        cls.user = get_user_model().objects.create_user("reviewer", password=cls.password)

    def setUp(self):
        context = patch.dict(os.environ, SMS_MODEL_SHA256="", URL_MODEL_SHA256="")
        context.start()
        self.addCleanup(context.stop)

    def test_home_and_protected_routes(self):
        self.assertEqual(self.client.get(reverse("index")).status_code, 200)
        for route in ("SMSPredict", "URLPredict", "LoadDataset", "TrainModels"):
            response = self.client.get(reverse(route))
            self.assertEqual(response.status_code, 302)
            self.assertIn(reverse("UserLogin"), response.url)
        for route in ("SMSPredictAction", "URLPredictAction", "Logout"):
            self.assertEqual(self.client.post(reverse(route)).status_code, 302)

    def test_login_csrf_and_post_logout(self):
        client = Client(enforce_csrf_checks=True)
        login_url = reverse("UserLoginAction")
        credentials = {"t1": self.user.username, "t2": self.password}
        self.assertEqual(client.post(login_url, credentials).status_code, 403)
        login_page = client.get(reverse("UserLogin"))
        self.assertContains(login_page, '<meta name="referrer" content="same-origin">')
        credentials["csrfmiddlewaretoken"] = client.cookies["csrftoken"].value
        response = client.post(login_url, credentials, follow=True)
        self.assertContains(response, "Welcome, reviewer")
        self.assertEqual(client.get(reverse("Logout")).status_code, 405)
        self.assertEqual(client.post(reverse("Logout")).status_code, 403)
        token = client.cookies["csrftoken"].value
        client.post(reverse("Logout"), {"csrfmiddlewaretoken": token})
        self.assertEqual(client.get(reverse("SMSPredict")).status_code, 302)

    def test_navigation_on_mobile_and_desktop(self):
        self.assertContains(self.client.get("/"), "Sign in to start")
        self.client.force_login(self.user)
        for route in ("UserLogin", "SMSPredict", "URLPredict", "LoadDataset", "TrainModels"):
            with self.subTest(route=route):
                page = self.client.get(reverse(route))
                self.assertContains(page, 'name="viewport"', count=1)
                self.assertContains(page, 'aria-current="page"')
                self.assertContains(page, reverse("Logout"))
                self.assertContains(page, '<main id="main"')

    def test_dataset_pages_and_label_filters(self):
        self.client.force_login(self.user)
        url = reverse("LoadDataset")
        first = self.client.get(url)
        self.assertEqual(first.context["total"], 5572)
        self.assertEqual(len(first.context["page"]), 25)
        for label in ("spam", "ham"):
            response = self.client.get(url, {"label": label, "page": 2})
            page = response.context["page"]
            self.assertEqual(page.number, 2)
            self.assertTrue(all(row["labels"].lower() == label for row in page))
            self.assertContains(response, f"?label={label}&amp;page=3")
        invalid = self.client.get(url, {"label": "<script>", "page": "oops"})
        self.assertEqual(invalid.context["page"].number, 1)
        self.assertEqual(invalid.context["label"], "")
        self.assertNotContains(invalid, "<script>")

    @patch("Spamapp.views.classify_sms")
    def test_hindi_choice_result_and_privacy(self, classify):
        self.client.force_login(self.user)
        text = "घर पर मिलते हैं।"
        classify.return_value = "SPAM"
        response = self.client.post(reverse("SMSPredictAction"), {"t1": text, "t2": "Hindi"})
        classify.assert_called_once_with(text, "Hindi")
        self.assertContains(response, 'value="Hindi" checked')
        self.assertContains(response, "Prediction: SPAM")
        self.assertContains(response, 'role="status"')
        self.assertNotContains(response, text)
        self.assertIn("no-store", response["Cache-Control"])

    def test_forms_explain_invalid_input_without_reflecting_it(self):
        self.client.force_login(self.user)
        for route in ("URLPredictAction", "SMSPredictAction"):
            value = "x" * 4097
            response = self.client.post(reverse(route), {"t1": value, "t2": "Hindi"})
            self.assertContains(response, 'role="alert"', status_code=400)
            self.assertContains(response, "4,096", status_code=400)
            self.assertNotContains(response, value, status_code=400)

    def test_rejected_login(self):
        response = self.client.post(
            reverse("UserLoginAction"), {"t1": "reviewer", "t2": "incorrect"}
        )
        self.assertEqual(response.status_code, 401)
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_model_free_pages_and_invalid_requests(self):
        self.client.force_login(self.user)
        for name in ("SMSPredict", "URLPredict", "LoadDataset", "TrainModels"):
            self.assertEqual(self.client.get(reverse(name)).status_code, 200)
        for name in ("SMSPredictAction", "URLPredictAction"):
            self.assertEqual(self.client.get(reverse(name)).status_code, 405)
            self.assertEqual(self.client.post(reverse(name), {}).status_code, 400)
        invalid = self.client.post(reverse("SMSPredictAction"), {"t1": "123", "t2": "English"})
        self.assertEqual(invalid.status_code, 400)

    def test_missing_models_are_independent_of_navigation(self):
        self.client.force_login(self.user)
        for route, fields in [
            ("SMSPredictAction", {"t1": "Hello", "t2": "English"}),
            ("URLPredictAction", {"t1": "https://example.invalid/"}),
        ]:
            self.assertContains(
                self.client.post(reverse(route), fields), "unavailable", status_code=503
            )
        dashboard = self.client.get(reverse("TrainModels"))
        self.assertContains(dashboard, "No matching URL report")
        self.assertNotContains(dashboard, "Random Forest URL Classification")

    @patch("Spamapp.inference.classifier")
    def test_url_form_does_not_echo_input(self, classifier):
        self.client.force_login(self.user)
        classifier.return_value.predict.return_value = [0]
        value = "https://example.invalid/private"
        response = self.client.post(reverse("URLPredictAction"), {"t1": value})
        self.assertContains(response, "Normal Link")
        self.assertNotContains(response, value)
        self.assertEqual(classifier.return_value.predict.call_args[0][0].shape, (1, 85))

    def test_dashboard_displays_separate_reports(self):
        self.client.force_login(self.user)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, CLASSIFIER_DIR=tmp, SMS_MODEL_SHA256="a" * 64, URL_MODEL_SHA256="b" * 64
        ):
            result = evaluation.score([0, 1], [0, 1])
            evaluation.write_report(Path(tmp), "sms", "a" * 64, [result, result])
            evaluation.write_report(Path(tmp), "url", "b" * 64, [result])
            page = self.client.get(reverse("TrainModels"))
            for label in ("English SMS", "Hindi SMS", "URL · PhiUSIIL", "Predicted Phishing"):
                self.assertContains(page, label)
            self.assertContains(page, "Confusion matrix", count=3)
            self.assertContains(page, "<progress", count=12)


class BackupInspectionTests(SimpleTestCase):
    @patch("Spamapp.inference.pickle.loads")
    def test_backup_hash_and_array_checks_never_deserialize_models(self, loads):
        import numpy as np

        from .verify_artifacts import inspect_backup

        content = b"placeholder for checksum checks"
        digest = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, SMS_MODEL_SHA256=digest, URL_MODEL_SHA256=digest
        ):
            directory = Path(tmp)
            self.assertTrue(all(not row[2] for row in inspect_backup(directory)))
            for name in inference.MODEL_FILES.values():
                (directory / name).write_bytes(content)
            np.save(directory / "en_X.npy", np.ones((2, 3)))
            np.save(directory / "hi_X.npy", np.ones((2, 3)))
            np.save(directory / "Y.npy", np.array([0, 1]))
            self.assertTrue(all(row[2] for row in inspect_backup(directory)))
            np.save(directory / "hi_X.npy", np.array(["one", "two"]))
            self.assertFalse(all(row[2] for row in inspect_backup(directory)))
            np.save(directory / "hi_X.npy", np.ones((3, 3)))
            self.assertFalse(all(row[2] for row in inspect_backup(directory)))
            loads.assert_not_called()

    def test_malformed_report_cannot_break_dashboard(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, CLASSIFIER_DIR=tmp, SMS_MODEL_SHA256="e" * 64
        ):
            (Path(tmp) / "sms-report.json").write_text("incomplete")
            self.assertEqual(evaluation.reports("sms"), [])
