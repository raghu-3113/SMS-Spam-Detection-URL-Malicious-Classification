"""Browser checks for the local Django app, using a disposable test database."""

import secrets
from pathlib import Path
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.contrib.staticfiles.testing import StaticLiveServerTestCase
from playwright.sync_api import sync_playwright


class InterfaceTests(StaticLiveServerTestCase):
    @patch.dict("os.environ", SMS_MODEL_SHA256="", URL_MODEL_SHA256="")
    def test_workspace(self):
        password = secrets.token_urlsafe(30)
        get_user_model().objects.create_user("reviewer", password=password)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="chrome")
            try:
                for width in (1360, 390, 320):
                    with self.subTest(width=width):
                        page = browser.new_page(viewport={"width": width, "height": 900})
                        try:
                            self.check_workspace(page, width, password)
                        finally:
                            page.close()
            finally:
                browser.close()

    def check_workspace(self, page, width, password):
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(12000)
        captures = {1360: {"home", "overview", "sms"}, 390: {"url"}}

        def check_layout(name):
            self.assertTrue(
                page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name
            )
            self.assertFalse(errors)
            if name in captures.get(width, set()):
                output = Path("shots")
                output.mkdir(exist_ok=True)
                page.screenshot(path=output / f"{name}.png")

        def navigate(name):
            navigation = page.get_by_role("navigation", name="Workspace")
            navigation.get_by_role("link", name=name, exact=True).click()

        def click(label):
            page.get_by_role("button", name=label, exact=True).click()

        def submit(label, path, status):
            with page.expect_response(lambda response: response.url.endswith(path)) as event:
                click(label)
            self.assertEqual(event.value.status, status)

        page.goto(self.live_server_url + "/")
        self.assertTrue(page.locator("img").evaluate("image => image.naturalWidth > 0"))
        check_layout("home")
        page.get_by_role("link", name="Sign in to start").click()
        check_layout("login")
        page.get_by_label("Username").fill("reviewer")
        page.get_by_label("Password").fill(password)
        submit("Sign in", "UserLoginAction", 302)
        page.get_by_text("Welcome, reviewer").wait_for()
        check_layout("overview")

        navigate("SMS")
        sample = page.locator("#sample")
        click("Use example")
        self.assertIn("library", sample.input_value())
        click("Clear")
        hindi = page.locator("input[value=Hindi]")
        hindi.check()
        click("Use example")
        self.assertIn("पुस्तकालय", sample.input_value())
        page.locator("h1").click()
        check_layout("sms")
        submit("Check message", "SMSPredictAction", 503)
        page.get_by_role("alert").wait_for()
        self.assertTrue(hindi.is_checked())
        self.assertEqual(sample.input_value(), "")

        navigate("URL")
        click("Use example")
        self.assertIn("example.invalid", sample.input_value())
        page.locator("h1").click()
        check_layout("url")
        sample.fill("ftp://example.invalid")
        submit("Check URL", "URLPredictAction", 400)
        self.assertTrue(page.get_by_role("alert").is_visible())
        click("Use example")
        self.assertFalse(page.get_by_role("alert").count())
        submit("Check URL", "URLPredictAction", 503)

        navigate("Dataset")
        self.assertEqual(page.locator("tbody tr").count(), 25)
        page.get_by_role("link", name="Spam", exact=True).click()
        page.get_by_role("link", name="Next").click()
        self.assertEqual(page.locator("tbody .spam").count(), 25)
        self.assertIn("page=2", page.url)
        check_layout("dataset")

        navigate("Evaluation")
        page.get_by_text("No matching URL report", exact=False).wait_for()
        check_layout("evaluation")
        click("Sign out")
        page.get_by_role("link", name="Sign in to start").wait_for()
        page.goto(self.live_server_url + "/SMSPredict.html")
        self.assertIn("UserLogin.html", page.url)
