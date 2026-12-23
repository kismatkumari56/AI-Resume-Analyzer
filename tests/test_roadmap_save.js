const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const script = fs.readFileSync(
    path.join(__dirname, "../static/script.js"),
    "utf8"
);

function startRoadmap(fetch) {
    const ready = [];
    const error = { textContent: "" };
    const progress = { textContent: "" };
    const bar = { style: {}, setAttribute() {} };
    const checkbox = {
        checked: false,
        disabled: false,
        dataset: {
            roadmapId: "older-roadmap",
            taskId: "task-1",
            saveUrl: "/roadmap/toggle",
        },
        getAttribute() { return this.dataset.taskId; },
        closest() { return { querySelector: () => error }; },
        addEventListener(event, listener) { this.change = listener; },
    };
    const document = {
        documentElement: { removeAttribute() {} },
        querySelectorAll: () => [checkbox],
        querySelector: () => null,
        getElementById: (id) => ({
            "roadmap-progress-text": progress,
            "roadmap-progress-bar": bar,
        })[id] || null,
        addEventListener(event, callback) { ready.push(callback); },
    };
    vm.runInNewContext(script, { document, fetch });
    ready.forEach((callback) => callback());

    return { checkbox, error, progress, bar };
}

for (const failure of [
    ["network failure", async () => { throw new Error("offline"); }],
    ["HTTP failure", async () => ({ ok: false })],
]) {
    test(failure[0] + " restores the saved checkbox and progress", async () => {
        let attempts = 0;
        const { checkbox, error, progress, bar } = startRoadmap(
            async (url, options) => {
                assert.equal(url, "/roadmap/toggle");
                assert.deepEqual(JSON.parse(options.body), {
                    roadmap_id: "older-roadmap",
                    task_id: "task-1",
                    completed: attempts < 2,
                });
                attempts++;
                if (attempts !== 2) return failure[1]();
                return {
                    ok: true,
                    json: async () => ({
                        status: "success",
                        completed_task_ids: ["task-1"],
                    }),
                };
            }
        );

        checkbox.checked = true;
        await checkbox.change();
        assert.equal(checkbox.checked, false);
        assert.equal(checkbox.disabled, false);
        assert.match(progress.textContent, /^0 of 1/);
        assert.equal(bar.style.width, "0%");
        assert.match(error.textContent, /Could not save/);

        checkbox.checked = true;
        await checkbox.change();
        assert.equal(checkbox.checked, true);
        assert.match(progress.textContent, /^1 of 1/);
        assert.equal(error.textContent, "");

        checkbox.checked = false;
        await checkbox.change();
        assert.equal(checkbox.checked, true);
        assert.match(progress.textContent, /^1 of 1/);
        assert.equal(bar.style.width, "100%");
        assert.match(error.textContent, /Could not save/);
        assert.equal(attempts, 3);
    });
}
