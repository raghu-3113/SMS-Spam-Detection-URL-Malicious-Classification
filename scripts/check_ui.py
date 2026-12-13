import os, secrets, subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright
from urllib.parse import urlparse

# Disposable account in the isolated test database.
if os.environ.get("GITHUB_ACTIONS") != "true":
    raise SystemExit("This script requires an isolated CI database.")
password = secrets.token_urlsafe(30)
subprocess.run(["python3", "manage.py", "shell", "-c",
    'import os;from django.contrib.auth import get_user_model; get_user_model().objects.create_user("reviewer",password=os.environ["LOCAL_TEST_PASS"])'],
    check=True, env=dict(os.environ, LOCAL_TEST_PASS=password))
out=Path("shots")
out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(channel="chrome")
    for size in [1360,390,320]:
        b=browser.new_page(viewport={"width":size,"height":900})
        errors=[]
        b.on("pageerror",lambda err:errors.append(str(err)))
        b.set_default_timeout(12000)
        b.on("response",lambda response: print(response.status,urlparse(response.url).path,flush=True) if response.request.resource_type=="document" else None)
        def shot(name):
            assert b.evaluate("document.documentElement.scrollWidth<=innerWidth"), (name, size,b.evaluate("document.documentElement.scrollWidth"))
            assert not errors,errors
            if (size, name) in {(1360, "home"), (1360, "overview"), (1360, "sms"), (390, "url")}:
                b.screenshot(path=out/f"{name}.png")
        def nav(name):
            b.get_by_role("navigation",name="Workspace").get_by_role("link",name=name,exact=True).click()
        def button(name):
            b.get_by_role('button',name=name,exact=True).click()
        b.goto("http://127.0.0.1:8173/")
        assert b.locator('img').evaluate('(el)=>el.naturalWidth>0')
        shot('home')
        b.get_by_role("link",name="Sign in to start").click()
        shot('login')
        b.get_by_label('Username').fill("reviewer")
        b.get_by_label('Password').fill(password)
        with b.expect_response(lambda r: r.url.endswith("UserLoginAction")) as response:
            button("Sign in")
        b.wait_for_load_state()
        print(response.value.status,b.title(),b.locator("h1").first.inner_text()[:80],flush=True)
        b.get_by_text("Welcome, reviewer").wait_for()
        shot('overview')
        nav("SMS")
        button("Use example")
        assert 'library' in b.locator('#sample').input_value()
        button("Clear")
        b.locator("input[value=Hindi]").check()
        button("Use example")
        assert "पुस्तकालय" in b.locator('#sample').input_value()
        b.mouse.move(0,0)
        b.locator('h1').click()
        shot("sms")
        with b.expect_response(lambda r: r.url.endswith('SMSPredictAction')) as r:
            button("Check message")
        assert r.value.status==503
        b.get_by_role("alert").wait_for()
        assert b.locator('input[value=Hindi]').is_checked()
        assert b.locator('#sample').input_value()==''
        nav("URL")
        button("Use example")
        assert 'example.invalid' in b.locator('#sample').input_value()
        b.locator('h1').click()
        shot("url")
        b.locator('#sample').fill("ftp://example.invalid")
        with b.expect_response(lambda r:r.url.endswith("URLPredictAction")) as r: button("Check URL")
        assert r.value.status == 400
        assert b.get_by_role('alert').is_visible()
        button("Use example")
        assert not b.get_by_role('alert').count()
        with b.expect_response(lambda r:r.url.endswith("URLPredictAction")) as r: button("Check URL")
        assert r.value.status==503
        nav('Dataset')
        assert b.locator("tbody tr").count()==25
        b.get_by_role("link",name="Spam",exact=True).click()
        b.get_by_role("link",name="Next").click()
        assert b.locator("tbody .spam").count()==25
        assert 'page=2' in b.url
        shot('dataset')
        nav('Evaluation')
        b.get_by_text('No matching URL report',exact=False).wait_for()
        shot('evaluation')
        button('Sign out')
        b.get_by_role("link",name="Sign in to start").wait_for()
        b.goto("http://127.0.0.1:8173/SMSPredict.html")
        assert "UserLogin.html" in b.url
        print("Passed browser checks",size,flush=True)
        b.close()
    browser.close()
