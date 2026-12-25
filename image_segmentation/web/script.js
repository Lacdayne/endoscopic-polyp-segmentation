document.getElementById("uploadBtn").addEventListener("click", () => {
    const fileInput = document.getElementById("imageInput");
    if (fileInput.files.length === 0) {
        alert("Chọn ảnh trước!");
        return;
    }

    const formData = new FormData();
    formData.append("image", fileInput.files[0]);

    // Upload ảnh
    fetch("/upload", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        if (data.error) {
            alert(data.error);
            return;
        }
        document.getElementById("originalImg").src = URL.createObjectURL(fileInput.files[0]);

        // Predict
        return fetch("/process", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ filename: data.filename })
        });
    })
    .then(res => res.json())
    .then(data => {
        if (data.result) {
            document.getElementById("resultImg").src = `/result/${data.result}`;
        }
    })
    .catch(err => console.error(err));
});
