const input = document.querySelector("#media");
const label = document.querySelector("#file-name");

if (input && label) {
  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    label.textContent = file ? `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB` : "mp4, mov, webm, jpg, png";
  });
}
