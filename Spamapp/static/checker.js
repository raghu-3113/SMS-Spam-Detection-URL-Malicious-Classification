// The form still works without JavaScript. Never store or forward its contents.
const form = document.querySelector("[data-check]");
if (form) {
  const sample = form.elements.t1;
  const counter = form.querySelector("#counter");
  const example = form.querySelector("[data-example]");
  const clear = form.querySelector("[data-clear]");
  const update = () => {
    counter.textContent = sample.value.length + " / " + sample.maxLength;
    clear.disabled = !sample.value;
    example.disabled = Boolean(sample.value);
  };
  const fill = (value) => {
    sample.value = value;
    update();
    sample.focus();
  };
  example.hidden = clear.hidden = counter.hidden = false;
  sample.addEventListener("input", update);
  example.addEventListener("click", () => {
    const hindi = form.elements.t2?.value === "Hindi";
    fill(hindi ? sample.dataset.hindi : sample.dataset.english);
  });
  clear.addEventListener("click", () => fill(""));
  // A previous prediction must never look like a result for a new sample.
  const dismiss = () => form.parentElement.querySelector(".notice")?.remove();
  form.addEventListener("input", dismiss);
  form.addEventListener("click", (event) => {
    if (event.target === example || event.target === clear) dismiss();
  });
  update();
}
