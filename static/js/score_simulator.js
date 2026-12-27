(() => {
    const root = document.getElementById("score-simulator");
    const get = id => root.querySelector("#sim-" + id);
    const {token, original, sections, labels} = JSON.parse(get("data").textContent);
    const edits = new Map();
    const section = get("section");
    const editor = get("text");
    const status = get("status");
    const signed = n => n > 0 ? "+" + n : String(n);
    let pending;

    function display(preview, priorities = []) {
        const body = root.querySelector("tbody");
        body.replaceChildren();
        function row(label, before, after, suffix = "") {
            const delta = after - before;
            const tr = body.insertRow();
            tr.insertCell().textContent = label;
            tr.insertCell().textContent = before + suffix;
            tr.insertCell().textContent = after + suffix;
            tr.insertCell().textContent = signed(delta) + (suffix ? " pp" : "");
        }
        row("Overall", original.score, preview.score);
        if (original.match !== null) row("Job match", original.match, preview.match, "%");
        for (const [name, value] of Object.entries(original.breakdown)) {
            row(name, value, preview.breakdown[name]);
        }
        get("ranking").replaceChildren(...priorities.map(item => {
            const li = document.createElement("li");
            li.textContent = item.section + " (" + signed(item.points) + " points)";
            return li;
        }));
    }

    function selectSection() {
        editor.value = edits.get(section.value) ?? sections[section.value];
        get("undo").disabled = !edits.has(section.value);
    }

    function changed() {
        pending?.abort();
        get("run").disabled = !edits.size;
        get("reset").disabled = !edits.size;
        get("undo").disabled = !edits.has(section.value);
        for (const option of section.options) {
            option.textContent = labels[option.value] + (edits.has(option.value) ? " (edited)" : "");
        }
        display(original);
        status.textContent = edits.size ? edits.size + " pending. Preview to update scores." : "Showing original scores.";
    }

    async function preview() {
        if (!edits.size) return;
        pending?.abort();
        const request = new AbortController();
        pending = request;
        get("run").disabled = true;
        status.textContent = "Calculating preview…";
        try {
            const response = await fetch(root.dataset.url, {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({token, edits: Object.fromEntries(edits)}),
                signal: request.signal
            });
            const data = await response.json();
            if (request.signal.aborted) return;
            if (!response.ok) {
                status.textContent = data.error || "Preview unavailable.";
                return;
            }
            display(data.preview, data.priorities);
            status.textContent = "Preview updated. Your original analysis is unchanged.";
        } catch {
            if (!request.signal.aborted) status.textContent = "Unable to preview. Please retry.";
        } finally {
            if (!request.signal.aborted) get("run").disabled = false;
        }
    }

    editor.addEventListener("input", () => {
        if (editor.value === sections[section.value]) edits.delete(section.value);
        else edits.set(section.value, editor.value);
        changed();
    });
    section.addEventListener("change", selectSection);
    get("run").addEventListener("click", preview);
    get("undo").addEventListener("click", () => {
        edits.delete(section.value);
        selectSection();
        changed();
        preview();
    });
    get("reset").addEventListener("click", () => {
        edits.clear();
        selectSection();
        changed();
    });
    selectSection();
    changed();
})();
