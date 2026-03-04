document.addEventListener('DOMContentLoaded', () => {
    // Tab switching logic
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));

            btn.classList.add('active');
            document.getElementById(btn.dataset.tab).classList.add('active');
        });
    });

    // File handling elements
    const inputs = {
        cover: document.getElementById('cover-input'),
        secret: document.getElementById('secret-input'),
        stego: document.getElementById('stego-input')
    };

    const zones = {
        cover: document.getElementById('cover-zone'),
        secret: document.getElementById('secret-zone'),
        stego: document.getElementById('stego-zone')
    };

    const previews = {
        cover: document.getElementById('cover-preview'),
        secret: document.getElementById('secret-preview'),
        stego: document.getElementById('stego-preview')
    };

    const buttonHide = document.getElementById('hide-btn');
    const buttonReveal = document.getElementById('reveal-btn');

    // Store selected files
    const files = {
        cover: null,
        secret: null,
        stego: null
    };

    // Initialize drag and drop + file selection
    Object.keys(inputs).forEach(key => {
        const input = inputs[key];
        const zone = zones[key];
        const preview = previews[key];

        // Click to upload
        input.addEventListener('change', (e) => {
            if (e.target.files.length) {
                handleFile(e.target.files[0], key);
            }
        });

        // Drag events
        zone.addEventListener('dragover', (e) => {
            e.preventDefault();
            zone.classList.add('dragover');
        });

        zone.addEventListener('dragleave', () => {
            zone.classList.remove('dragover');
        });

        zone.addEventListener('drop', (e) => {
            e.preventDefault();
            zone.classList.remove('dragover');
            if (e.dataTransfer.files.length) {
                handleFile(e.dataTransfer.files[0], key);
            }
        });
    });

    function handleFile(file, key) {
        if (!file.type.startsWith('image/')) {
            alert('Please select an image file');
            return;
        }

        files[key] = file;

        // Preview image
        const reader = new FileReader();
        reader.onload = (e) => {
            previews[key].src = e.target.result;
            previews[key].hidden = false;
            zones[key].classList.add('has-image');
        };
        reader.readAsDataURL(file);

        checkButtons();
    }

    function checkButtons() {
        buttonHide.disabled = !(files.cover && files.secret);
        buttonReveal.disabled = !files.stego;
    }

    // Hide Action
    buttonHide.addEventListener('click', async () => {
        const formData = new FormData();
        formData.append('cover', files.cover);
        formData.append('secret', files.secret);

        setLoading(buttonHide, true);

        try {
            const response = await fetch('/api/hide', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (response.ok) {
                const resultSection = document.getElementById('hide-result');
                const outImg = document.getElementById('stego-output');
                const dlBtn = document.getElementById('download-stego');

                outImg.src = data.result;
                dlBtn.href = data.result;
                resultSection.classList.remove('hidden');
            } else {
                alert('Error: ' + data.error);
            }
        } catch (e) {
            alert('Request failed: ' + e);
        } finally {
            setLoading(buttonHide, false);
        }
    });

    // Reveal Action
    buttonReveal.addEventListener('click', async () => {
        const formData = new FormData();
        formData.append('stego', files.stego);

        setLoading(buttonReveal, true);

        try {
            const response = await fetch('/api/reveal', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (response.ok) {
                const resultSection = document.getElementById('reveal-result');
                const outImg = document.getElementById('secret-output');
                const dlBtn = document.getElementById('download-secret');

                outImg.src = data.result;
                dlBtn.href = data.result;
                resultSection.classList.remove('hidden');
            } else {
                alert('Error: ' + data.error);
            }
        } catch (e) {
            alert('Request failed: ' + e);
        } finally {
            setLoading(buttonReveal, false);
        }
    });

    function setLoading(btn, isLoading) {
        const text = btn.querySelector('.btn-text');
        const loader = btn.querySelector('.loader');

        if (isLoading) {
            btn.disabled = true;
            text.classList.add('hidden');
            loader.classList.remove('hidden');
        } else {
            btn.disabled = false;
            text.classList.remove('hidden');
            loader.classList.add('hidden');
            checkButtons(); // re-check if we need to disable normally
        }
    }
});
