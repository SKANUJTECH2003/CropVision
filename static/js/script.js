// CropVision AI — shared front-end behaviour

function toggleChat() {
    const box = document.getElementById('chatbot');
    const icon = document.getElementById('chat-toggle-icon');
    box.classList.toggle('collapsed');
    icon.textContent = box.classList.contains('collapsed') ? '▲' : '▼';
}

// Open chat expanded by default after first paint on larger screens
document.addEventListener('DOMContentLoaded', () => {
    if (window.innerWidth > 768) {
        document.getElementById('chatbot').classList.remove('collapsed');
        document.getElementById('chat-toggle-icon').textContent = '▼';
    }
});

function appendMessage(text, who) {
    const body = document.getElementById('chat-body');
    const div = document.createElement('div');
    div.className = `chat-msg ${who}`;
    div.textContent = text;
    body.appendChild(div);
    body.scrollTop = body.scrollHeight;
}

async function sendChat() {
    const input = document.getElementById('chat-text');
    const message = input.value.trim();
    if (!message) return;

    appendMessage(message, 'user');
    input.value = '';

    try {
        const res = await fetch('/api/chatbot', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message })
        });
        const data = await res.json();
        appendMessage(data.reply, 'bot');
    } catch (err) {
        appendMessage('Connection me dikkat aayi, dobara try karein.', 'bot');
    }
}

// Animate growth-gauge circles found on result pages
function animateGauges() {
    document.querySelectorAll('.growth-gauge .fill').forEach(circle => {
        const pct = parseFloat(circle.dataset.value || '0');
        const radius = circle.r.baseVal.value;
        const circumference = 2 * Math.PI * radius;
        circle.style.strokeDasharray = `${circumference} ${circumference}`;
        circle.style.strokeDashoffset = circumference;
        requestAnimationFrame(() => {
            const offset = circumference - (pct / 100) * circumference;
            circle.style.strokeDashoffset = offset;
        });
    });
}
document.addEventListener('DOMContentLoaded', animateGauges);
