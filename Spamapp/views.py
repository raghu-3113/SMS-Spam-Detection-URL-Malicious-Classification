"""Authenticated HTML views. Importing the URL configuration performs no ML work."""

from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.shortcuts import redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_GET, require_POST

from .evaluation import reports
from .features import read_messages, split_messages
from .inference import ModelUnavailable, classify_sms, classify_url


@require_GET
def index(request):
    return render(request, "index.html")


@never_cache
@require_GET
def UserLogin(request):
    if request.user.is_authenticated:
        return render(request, "UserScreen.html")
    return render(request, "UserLogin.html")


@sensitive_post_parameters("t2")
@never_cache
@require_POST
def UserLoginAction(request):
    username = request.POST.get("t1", "").strip()
    password = request.POST.get("t2", "")
    user = None
    if username and password and len(username) <= 150 and len(password) <= 4096:
        user = authenticate(request, username=username, password=password)
    if user is None:
        return render(request, "UserLogin.html", {"data": "Login failed."}, status=401)
    login(request, user)
    return redirect("UserLogin")


@login_required
@require_POST
def sign_out(request):
    logout(request)
    return redirect("index")


@never_cache
@login_required
@require_GET
def LoadDataset(request):
    rows = read_messages()
    train, test = split_messages(rows)
    label = request.GET.get("label", "").lower()
    if label not in ("ham", "spam"):
        label = ""
    filtered = [row for row in rows if row["labels"].strip().lower() == label] if label else rows
    page = Paginator(filtered, 25).get_page(request.GET.get("page"))
    return render(
        request,
        "dataset.html",
        {
            "page": page,
            "label": label,
            "total": len(rows),
            "train_size": len(train),
            "test_size": len(test),
        },
    )


@never_cache
@login_required
@require_GET
def TrainModels(request):
    # Preserve the original route. It must never fit models or evaluate on demand.
    return render(
        request,
        "evaluation.html",
        {"sms_reports": reports("sms"), "url_reports": reports("url")},
    )


@login_required
@require_GET
def SMSPredict(request):
    return render(request, "SMSPredict.html")


@login_required
@require_GET
def URLPredict(request):
    return render(request, "URLPredict.html")


def _result(request, template, task, classify, *args):
    # Keep the language choice, never echo a submitted message or address.
    context = {"language": "Hindi" if task == "SMS" and args[1] == "Hindi" else "English"}
    try:
        if len(args[0]) > 4096:
            raise ValueError("Input is limited to 4,096 characters.")
        result = classify(*args)
    except ValueError as exc:
        return render(request, template, {**context, "data": str(exc)}, status=400)
    except ModelUnavailable:
        message = f"{task} prediction unavailable. Check the local model configuration."
        return render(request, template, {**context, "data": message}, status=503)
    context.update(prediction=result, flagged=result in ("SPAM", "Malicious Link"))
    return render(request, template, context)


@sensitive_post_parameters("t1")
@never_cache
@login_required
@require_POST
def SMSPredictAction(request):
    return _result(
        request,
        "SMSPredict.html",
        "SMS",
        classify_sms,
        request.POST.get("t1", ""),
        request.POST.get("t2", ""),
    )


@sensitive_post_parameters("t1")
@never_cache
@login_required
@require_POST
def URLPredictAction(request):
    return _result(
        request, "URLPredict.html", "URL", classify_url, request.POST.get("t1", "").strip()
    )
