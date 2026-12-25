document.addEventListener("DOMContentLoaded", () => {
  const BASE_URL = "http://127.0.0.1:5000";
  const videoInput = document.getElementById("videoUpload");
  const processBtn = document.getElementById("processBtn");
  const status = document.getElementById("status");
  const progressBar = document.getElementById("progressBar");
  const originalVideo = document.getElementById("originalVideo");
  const resultVideo = document.getElementById("resultVideo");

  let uploadedFilename = null;
  let resultUrl = null;

  function setProgress(percent) {
    progressBar.style.width = percent + "%";
  }

  // --- Upload video ---
  async function uploadVideo(file) {
    const formData = new FormData();
    formData.append("video", file);
    status.textContent = "⏳ Đang tải video...";
    setProgress(0);

    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${BASE_URL}/upload`, true);

      xhr.upload.onprogress = e => {
        if (e.lengthComputable) {
          setProgress(Math.round((e.loaded / e.total) * 50));
        }
      };

      xhr.onload = () => {
        if (xhr.status === 200) {
          const res = JSON.parse(xhr.responseText);
          uploadedFilename = res.filename;
          status.textContent = "✅ Upload thành công!";
          setProgress(50);

          // Hiển thị video gốc
          originalVideo.src = `${BASE_URL}/uploads/${uploadedFilename}?t=${new Date().getTime()}`;
          originalVideo.load();
          resolve();
        } else {
          status.textContent = "❌ Upload thất bại!";
          reject();
        }
      };

      xhr.onerror = () => reject();
      xhr.send(formData);
    });
  }

  // --- Process video ---
  async function processVideo() {
    if (!uploadedFilename) {
      alert("Vui lòng upload video trước!");
      return;
    }
    setProgress(50);
    status.textContent = "⏳ Đang xử lý video...";

    try {
      const res = await fetch(`${BASE_URL}/process`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: uploadedFilename })
      });
      const data = await res.json();

      if (res.ok) {
        setProgress(100);
        status.textContent = "✅ Xử lý xong!";
        const resultName = data.result;
        resultUrl = `${BASE_URL}/result/${resultName}?t=${new Date().getTime()}`; // tránh cache

        // Hiển thị video overlay
        resultVideo.src = resultUrl;

        // Chờ video sẵn sàng trước khi play
        resultVideo.onloadedmetadata = () => {
          resultVideo.play().catch(err => console.log(err));
        };

      } else {
        status.textContent = "❌ Lỗi khi xử lý video!";
      }
    } catch (err) {
      status.textContent = "❌ Lỗi: " + err;
    }
  }

  processBtn.addEventListener("click", async () => {
    if (!videoInput.files.length) {
      alert("Vui lòng chọn video!");
      return;
    }
    await uploadVideo(videoInput.files[0]);
    await processVideo();
  });
});
