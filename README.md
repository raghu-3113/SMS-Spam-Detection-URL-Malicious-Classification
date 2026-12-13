# SMS Spam Detection & Malicious URL Classification

**SignalCheck** is a Django workspace for reviewing English and Hindi text messages, inspecting links without visiting them and exploring the data behind the classifiers.

**Multilingual BERT for English and Hindi SMS · 85 structural features for URLs**

![Python 3.12](https://img.shields.io/badge/Python-3.12-29577E?style=flat&logo=python&logoColor=white)
![Django 5.2](https://img.shields.io/badge/Django-5.2-17634B?style=flat&logo=django&logoColor=white)
![Sentence Transformers with multilingual BERT](https://img.shields.io/badge/Sentence_Transformers-mBERT-455983?style=flat)
![scikit-learn Random Forest](https://img.shields.io/badge/scikit--learn-Random_Forest-995016?style=flat&logo=scikitlearn&logoColor=white)

This industry-guided **B.Tech project at Sai Spurthi Institute of Technology** explores how to flag suspicious messages and links for manual review. A keyword list can miss a paraphrased offer, while a URL may contain very little natural language. The Django application uses a different representation for each task and displays a label in the browser.

| Input | Pipeline | Displayed labels |
| --- | --- | --- |
| SMS | Multilingual BERT and a language-specific Random Forest | `HAM` (legitimate) or `SPAM` |
| URL | Normalized lengths and character counts for XGBoost | `Normal Link` or `Malicious Link` |

> [!NOTE]
> **Academic scope.** The [`academic-original` tag](https://github.com/raghu-3113/SMS-Spam-Detection-URL-Malicious-Classification/tree/academic-original) preserves the original coursework. This edition adds authenticated sessions, offline evaluation, duplicate handling and automated tests. The web app starts without model files. Predictions require [trusted local artifacts](#model-setup).
>
> The [external evaluation](#recovered-model-results) found that the URL classifier flagged **498 of 500 legitimate links**. Use this project for study only. A prediction cannot establish whether a link is safe.

[Screenshots](#application-screenshots) · [Setup](#local-setup) · [Architecture](#system-architecture) · [Prediction](#prediction-workflow) · [Datasets](#datasets-and-evaluation) · [Results](#recovered-model-results) · [Models](#model-setup) · [Testing](#verification-and-limitations) · [Team](#academic-context-and-team)

## Application screenshots

![SignalCheck landing page](docs/screenshots/home.png)

| Signed-in workspace | Hindi SMS example |
| --- | --- |
| [![Workspace with both checks and research tools](docs/screenshots/overview.png)](docs/screenshots/overview.png) | [![Hindi example in the SMS form](docs/screenshots/sms.png)](docs/screenshots/sms.png) |

[Open the mobile URL checker screenshot](docs/screenshots/url.png)

These captures come from a running Django test server in Chrome. They show example inputs before submission. The [previous release](https://github.com/raghu-3113/SMS-Spam-Detection-URL-Malicious-Classification/tree/6fbe80b23f834189ba3d6c7fb17a1317914af517/docs/screenshots) documents the original interface running with the recovered models. The historical `english.png` and `dashboard.png` captures came from that separate legacy environment.

## Local setup

Use Git, a POSIX shell and Python 3.12. This environment supports the web interface, feature checks and test suite. See [Model setup](#model-setup) for the separate environment used with the recovered classifiers.

```sh
git clone https://github.com/raghu-3113/SMS-Spam-Detection-URL-Malicious-Classification.git
cd SMS-Spam-Detection-URL-Malicious-Classification
python3.12 -m venv ../sms-url-venv
. ../sms-url-venv/bin/activate
python -m pip install -r requirements-web.txt
export DJANGO_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(55))')"
export DJANGO_DEBUG=1
python -B manage.py migrate
python -B manage.py createsuperuser
python -B manage.py runserver 127.0.0.1:8000 --noreload
```

1. Open `http://127.0.0.1:8000/`. Choose **Sign in** and use the Django account you created.
2. **SMS** and **URL** open the two checkers. Select the language before using an SMS example. **Clear** empties the field. The forms also work without JavaScript.
3. **Dataset** shows 25 bilingual messages per page. Select Ham or Spam to filter the source rows. Training and holdout counts refer to all cleaned pairs.
4. **Evaluation** reads saved reports and explains missing results. It never trains on a web request.
5. **Sign out** ends the session.

No prediction history is stored. Inputs are sent to the local Django server for classification. Leave out sensitive messages, credentials and private links. If you have no trusted model files, the forms will report that prediction is unavailable. You can still explore the dataset and test validation.

Keep debug mode local. [Settings](Spam/settings.py) default to debug off, loopback hosts and a required secret. Keep a stable random secret outside Git to preserve sessions between restarts. Set `DJANGO_HTTPS=1` only behind working HTTPS to redirect HTTP and require secure cookies. Enable `DJANGO_HSTS_SECONDS` only after verifying permanent HTTPS support. Its default is zero. The separate `DJANGO_HSTS_SUBDOMAINS` and `DJANGO_HSTS_PRELOAD` flags default off. Leave them off for local use. The original [dependency snapshot](installed_requirements.txt) remains unchanged.

## System architecture

```mermaid
flowchart TB
    Browser["Browser"] --> Routes["Django routes"]
    Routes --> Auth["Django authentication"]
    Auth <--> DB[("SQLite sessions and users")]
    Auth --> Views["Protected views"]
    Views --> Data["Dataset and split counts"]
    Views --> Reports["Offline JSON reports"]
    Views --> Predict["Prediction on demand"]
    Data --> HTML["Django templates"]
    Reports --> HTML
    Predict --> HTML
    HTML --> Browser
    classDef input fill:#e8f1fc,stroke:#446995,color:#16365b
    classDef core fill:#d9f3ec,stroke:#187259,color:#0f493b
    class Browser,DB input
    class Auth,Views,HTML core
```

The [project router](Spam/urls.py) delegates to [Spamapp/urls.py](Spamapp/urls.py). [Views](Spamapp/views.py) handle requests while [inference](Spamapp/inference.py) loads only the selected classifier. The SMS encoder is initialized on its first use. Django startup, migrations and report viewing require no model download. [Spamapp/models.py](Spamapp/models.py) defines no custom tables.

<details>
<summary><strong>HTML routes and form fields</strong></summary>

POST forms require Django CSRF tokens. Invalid prediction input returns HTTP 400. A missing or incompatible classifier returns HTTP 503.

| Route | Purpose |
| --- | --- |
| GET `/` or `/index.html` | Public home page |
| GET `/UserLogin.html` | Login form or signed-in menu |
| POST `/UserLoginAction` | `t1` username and `t2` password |
| POST `/Logout` | End the current session |
| GET `/LoadDataset` | Bilingual SMS data and split sizes |
| GET `/TrainModels` | Historical route name for read-only evaluation results |
| GET `/SMSPredict.html` | SMS form |
| POST `/SMSPredictAction` | `t1` message and `t2` language |
| GET `/URLPredict.html` | URL form |
| POST `/URLPredictAction` | `t1` URL |

Django administration is mounted at `/admin/`.

</details>

## Prediction workflow

```mermaid
flowchart TD
    SMS["SMS and language"] -->|English| Clean["Clean English text"]
    SMS -->|Hindi| Raw["Use submitted text"]
    Clean --> BERT["Multilingual BERT encoding"]
    Raw --> BERT
    BERT --> RF["Selected Random Forest"]
    RF --> Label["HAM or SPAM"]
    URL["URL string"] --> Split["Split the URL"]
    Split --> Counts["Measure 85 features"]
    Counts --> Norm["Apply L2 normalization"]
    Norm --> Model["XGBoost from xgb.txt"]
    Model --> Result["Normal or malicious"]
    classDef input fill:#e8f1fc,stroke:#446995,color:#16365b
    classDef core fill:#d9f3ec,stroke:#187259,color:#0f493b
    class SMS,URL input
    class Label,Result core
```

### SMS messages

[Feature preparation](Spamapp/features.py) applies Unicode NFC normalization and trims both languages. The English cleaner lowercases text and replaces runs outside `a–z` with spaces. Hindi retains its script, numbers and punctuation. Empty results are rejected. For example, `Meet at 5 pm!` and `Meet at 7 pm!` become the same English input.

Both paths use Sentence Transformers to encode text into finite numeric vectors. The [optional offline experiment](Spamapp/evaluation.py) fits separate English and Hindi Random Forests on training rows only. New experiments use 100 trees and seed 42. The original training seed is unknown. Prediction selects the corresponding estimator and maps 0 to `HAM` and 1 to `SPAM`. The encoder is used for feature extraction without fine-tuning.

### URLs

Python's `urlsplit` separates the URL components. The [feature function](Spamapp/features.py) measures five strings — the full URL, network location, path, query and fragment. For each, it computes length and 16 character counts. This gives **5 × 17 = 85 features** in the original order. It then applies L2 normalization. The scheme contributes through the full URL.

The archived URL example uses `https://example.invalid/a?x=1#top`. This string has 33 characters, three slashes and one dot. The classifier sees only structural measurements. It cannot inspect redirects or page content. A `Normal Link` result is no guarantee of safety.

## Datasets and evaluation

### English and Hindi SMS

The [source CSV](Dataset/data-en-hi-de-fr.csv) contains **5,572 records** including 415 duplicate rows beyond the first occurrence. It has 4,825 ham and 747 spam labels. The app uses `labels`, `text` and `text_hi`. The German and French columns are unused. The source and translation method are undocumented.

The split excludes three pairs whose English text becomes empty. Pairs sharing either normalized translation belong to one group, including transitive matches. Each group contributes its lexicographically first pair. Conflicting labels stop the split. The remaining pairs are ranked by a seeded SHA-256 hash within each class and approximately 20% per class go to the holdout.

| Partition | Ham | Spam | Total |
| --- | ---: | ---: | ---: |
| Train | 3,587 | 463 | 4,050 |
| Holdout | 897 | 116 | 1,013 |

This policy keeps repeated text out of the opposite partition. It also discards some translation variants and changes class prevalence. It applies to new experiments. The training rows for archived models are unknown.

### External URL benchmark

The [evaluation CSV](evaluation/phiusiil_counts.csv) contains 500 legitimate and 500 phishing examples, each from a distinct hostname. It stores only the application label and 85 integer measurements. The [builder](Spamapp/benchmark.py) checks the source checksum, ranks URLs by SHA-256, rejects invalid inputs and selects one eligible example per hostname until both quotas are full. UCI's labels are inverted to match the app's convention of 0 for normal and 1 for malicious.

**Attribution** · Adapted from Arvind Prasad and Shalini Chandra (2024), [PhiUSIIL Phishing URL (Website)](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset), UCI Machine Learning Repository, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The adaptation samples rows, reverses labels and replaces URLs with derived measurements. This license applies to the benchmark data.

The benchmark is reserved for external evaluation. It covers phishing, one category of malicious links. Its class balance is artificial, and overlap with an unknown historical training corpus cannot be ruled out. The original [URL examples](Dataset/testURL.txt) carry no labels and play no role in scoring.

To reproduce the benchmark, download the [UCI source CSV](https://archive.ics.uci.edu/static/public/967/data.csv) as `../phiusiil.csv` and keep the addresses as inert data.

```sh
python -B test1.py --prepare ../phiusiil.csv --output ../reproduced-counts.csv
cmp evaluation/phiusiil_counts.csv ../reproduced-counts.csv
```

## Recovered model results

The academic backup supplied two fitted Random Forests and a binary XGBoost classifier. The checks below used those saved models without retraining. The model files remain outside the repository.

### URL classification

The recovered classifier flagged **954 of 1,000** examples in the [PhiUSIIL sample](evaluation/phiusiil_counts.csv). It caught 456 of 500 phishing examples but also flagged 498 of 500 legitimate examples. That gives a **99.6% false-positive rate** on this sample.

| Actual class | Predicted normal | Predicted malicious |
| --- | ---: | ---: |
| Legitimate | 2 | 498 |
| Phishing | 44 | 456 |

Accuracy was **45.8%**, macro precision **26.073%**, macro recall **45.8%** and macro F1 **31.728%**. Each of the 1,000 predictions matched when the original pandas feature extraction and scikit-learn normalization were used. XGBoost 1.0.2 and 1.6.2 produced the same confusion matrix. The original URL training data is unavailable, so the reason for the high false-positive rate remains unresolved.

### SMS classification

The two feature caches each contain 5,572 finite, 768-dimensional vectors. Every entry in `Y.npy` matches the corresponding CSV label. Both forests processed their full caches. For a reproducibility check, 12 ham and 12 spam rows were selected with NumPy `RandomState(42)` and encoded in both languages. All 48 vectors had cosine similarity above 0.9999 to their cached counterparts and produced matching classifications.

These checks establish compatibility. **Held-out SMS accuracy remains unknown.** The original training indices are unavailable. The [academic evaluation code](https://github.com/raghu-3113/SMS-Spam-Detection-URL-Malicious-Classification/blob/957c8ae239db3a98c7e3fec295ec74aca0c93d13/Spamapp/views.py#L111-L117) resplits the SMS arrays after loading the forests. Its second row, labeled “Random Forest URL Classification” in the archived screenshots, measures Hindi SMS predictions. Neither historical row establishes URL performance.

### Reading the dashboard

The dashboard checks each saved report against the dataset digest and configured model digest. The URL benchmark can be displayed independently. An SMS holdout report requires a documented split from a separate training run.

## Model setup

Keep trusted model files outside Git. `CLASSIFIER_DIR` selects the directory and defaults to `model/`. Run the backup checker against an extracted copy before considering inference.

```sh
python -B -m Spamapp.verify_artifacts ../academic-backup/model
```

The checker compares supplied SHA-256 digests without deserializing classifiers. A digest calculated from the same upload detects changes between copies but cannot independently establish provenance. The checker also inspects the optional caches `en_X.npy`, `hi_X.npy` and `Y.npy` for numeric shapes, finite feature values, binary labels and matching dimensions. Missing or unverified items yield a nonzero exit status. New predictions do not require the caches.

| Resource | Requirement |
| --- | --- |
| `models.pckl` | Two scikit-learn 0.22.2.post1 Random Forests, English then Hindi, with 100 trees each. Set `SMS_MODEL_SHA256` from a verified source. |
| Local encoder | Set `SMS_ENCODER_DIR` to a trusted snapshot compatible with the estimators. The check used [multilingual cased BERT](https://huggingface.co/google-bert/bert-base-multilingual-cased/tree/3f076fdb1ab68d5b2880cb87a0886f315b8146f8) with mean pooling. |
| `xgb.txt` | A pickled `XGBClassifier` with 100 trees and 85 inputs. The saved booster records XGBoost 1.0.2. Set `URL_MODEL_SHA256` independently. |

**Only load trusted files.** Pickles can execute code. Restart Django after replacing any resources. The Python 3.12 setup above covers web navigation and tests. For the recovered models, the browser check used a separate, isolated CPU environment with Python 3.7.17, Django 2.1.7, NumPy 1.21.6, scikit-learn 0.22.2.post1, XGBoost 1.6.2, PyTorch 1.13.1, Transformers 4.30.2 and Sentence Transformers 2.2.2. Compatibility of these pickles with current library versions is unverified.

<details>
<summary><strong>Offline commands for trusted environments</strong></summary>

- `python -B test.py --samples` predicts the 22 unlabeled messages in [test_sms.csv](Dataset/test_sms.csv), alternating between English and Hindi.
- `python -B test1.py` prompts for individual URLs. `python -B test1.py --evaluate` writes `url-report.json` using the external benchmark. It refuses to overwrite an existing report.
- `python -B test.py --train ../new-sms-experiment` explicitly trains two **new** classifiers and writes `models.pckl` and `sms-report.json` into a new directory. This optional command requires the encoder and prints the resulting model digest. It cannot recover original weights.

</details>

## Verification and limitations

Run the checks from the repository root with the environment activated and `DJANGO_SECRET_KEY` set.

```sh
python -B test.py
python -B test1.py --check
python -B manage.py check
python -B manage.py test
```

For the optional browser test, install Google Chrome and run the following commands in the same environment.

```sh
python -m pip install playwright==1.56.0
python -B manage.py test scripts.check_ui
```

The [browser checks](scripts/check_ui.py) create a temporary database, sign in, test both forms without model files, filter the dataset and sign out. They check for page overflow at 320, 390 and 1,360 pixels and save screenshots in `shots/`. GitHub Actions installs Noto fonts for Hindi and publishes the captures as a short-lived artifact.

The [tests](Spamapp/tests.py) cover session protection, CSRF, form validation, split integrity, preprocessing, model loading and dashboard labels. They use test doubles for the encoder and classifiers. The application can be checked without training models or contacting external services.

The legacy environment uses Python 3.7 and Django 2.1.7. Both are out of support. PyPI has withdrawn the pinned `safetensors` release and lists security advisories for several legacy packages. Treat the original dependency file as a historical record. Never reuse secrets from the historical code or bytecode. Future work should recover the original training splits and URL label definitions, investigate the false positives and establish a supported inference environment before any public service.

## Repository map

```text
.
├── Dataset/                     Original academic inputs
├── docs/screenshots/            Captures from the running application
├── evaluation/                  Derived URL benchmark
├── Spam/                        Django settings, routing and WSGI
├── Spamapp/
│   ├── static/                  Styles, form controls and local illustration
│   ├── templates/               HTML pages, menu and report tables
│   ├── benchmark.py             External sample builder and reader
│   ├── evaluation.py            Offline fit, evaluation and reports
│   ├── features.py              Shared preprocessing and grouped split
│   ├── inference.py             Verified loading and predictions
│   ├── tests.py                 Application and pipeline tests
│   ├── urls.py                  Application routes
│   ├── verify_artifacts.py      Non-executing backup checks
│   └── views.py                 Authenticated web workflows
├── requirements-web.txt        Web interface and tests on Python 3.12
├── installed_requirements.txt   Historic environment snapshot
├── manage.py                    Django command line
├── test.py                      SMS experiment commands
├── test1.py                     URL benchmark and prediction commands
└── README.md
```

## Academic context and team

This project was completed as **B.Tech coursework in Artificial Intelligence and Data Science at Sai Spurthi Institute of Technology**, with **JNTU Hyderabad** listed as the university. The project framework and guidance came from industry. The team focused on understanding, running, analyzing and presenting the classification workflows.

**Team members** · V. Jahnavi · N. Raghu Babu · R. L. Amrutha Valli · T. Pradeep

**License** · The original project has no software license file. The external data attribution above applies to the derived URL benchmark.
