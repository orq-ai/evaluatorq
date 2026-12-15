'use strict';
/* Drives insights-run-form.js against the markup render_run_form produces (passed in by the Python test). */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {Document, DOMParser} = require('./minidom.cjs');

// Read the fixtures from stdin, not an env var: on Linux a single env string is
// capped at 128KB (MAX_ARG_STRLEN), and the rendered form markup exceeds it, so
// exec("node") fails with E2BIG ("Argument list too long"). stdin has no such cap.
const fixtures = JSON.parse(fs.readFileSync(0, 'utf8'));
const source = fs.readFileSync(path.resolve(__dirname, '../../src/evaluatorq/dashboard/static/insights-run-form.js'), 'utf8');

const FACET_MARKUP = '<div class="finder-controls"><span class="addwrap"><div class="finder-facets" id="menu">'
  + '<label><input form="insights-new-form" type="checkbox" name="facet_agent_name" value="support-bot"><span>support-bot</span></label>'
  + '</div></span></div>';

function response(body, {status = 200, redirected = false, url = '', contentType = 'text/html'} = {}) {
  return {
    ok: status < 400, status, redirected, url,
    headers: {get: name => (name.toLowerCase() === 'content-type' ? contentType : null)},
    text: async () => body, json: async () => JSON.parse(body),
  };
}

function started(url) {
  return response(JSON.stringify({url}), {contentType: 'application/json'});
}

function boot(handlers) {
  const document = new Document(fixtures.form);
  const calls = [];
  const processed = [];
  const location = {assigned: null, assign(url) { this.assigned = url; }};
  const window = {location, htmx: {process: element => processed.push(element)}, Event: function (type, options) {
    this.type = type;
    this.bubbles = options && options.bubbles;
  }};
  const fetch = async (url, options = {}) => {
    calls.push({url: String(url), options});
    const pathname = String(url).split('?')[0];
    const handler = handlers[pathname];
    if (!handler) throw new Error('unexpected request ' + url);
    return handler(String(url), options);
  };
  const context = vm.createContext({
    window, document, fetch, DOMParser, URLSearchParams, FormData, AbortController, File, console, setTimeout, clearTimeout, Promise,
  });
  vm.runInContext(source, context);
  const form = document.getElementById('insights-new-form');
  return {document, form, calls, window, processed, location};
}

const tick = () => new Promise(resolve => setImmediate(resolve));
const visibleStep = form => form.querySelectorAll('[data-step]').filter(section => !section.hidden).map(section => section.dataset.step);
const checked = (form, name) => form.querySelectorAll('input[name="' + name + '"]:checked').map(input => input.value);
const baseHandlers = () => ({
  '/insights/facets': () => response(FACET_MARKUP),
  '/insights/files': () => response('<p class="insights-muted">No recent trace files.</p>'),
  '/insights/finder-preview': () => response('<p>Finder export is ready.</p>'),
  '/insights/new/plan': () => response('<ol class="irf-stages"><li>Filter recent traces</li></ol>'),
});

async function main() {
  {
    const app = boot(baseHandlers());
    await tick();
    assert.equal(app.processed.length, 1, 'mounting processes the form with htmx');
    assert.deepEqual(visibleStep(app.form), ['1'], 'the form opens on step 1');
    assert.equal(app.calls.filter(call => call.url.startsWith('/insights/facets')).length, 1, 'the picker loads on mount');
    assert.ok(app.form.querySelector('#menu'), 'the picker markup lands in the form');
  }

  {
    const app = boot(baseHandlers());
    await tick();
    const question = app.form.querySelector('textarea[name="query"]');
    const compiler = app.form.querySelector('[data-compiler-model]');
    assert.equal(app.form.querySelector('[data-source="orq"]').hidden, false, 'the Orq fields show on the first tab');
    assert.equal(compiler.hidden, true, 'the compiler picker is hidden while the question is blank');
    question.value = 'refunds';
    question.dispatchEvent({type: 'input', bubbles: true, target: question});
    assert.equal(compiler.hidden, false, 'the compiler picker shows once there is a question');
    question.value = '';
    question.dispatchEvent({type: 'input', bubbles: true, target: question});
    assert.equal(compiler.hidden, true);
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    assert.deepEqual(visibleStep(app.form), ['2'], 'a blank question is allowed: it analyzes every trace in the window');
    app.form.querySelector('[data-irf-back]').click();
    app.form.querySelector('input[name="source"][value="file"]').click();
    assert.equal(app.form.querySelector('[data-source="orq"]').hidden, true, 'the Orq fields hide on the file tab');
    assert.equal(app.form.querySelector('[data-source="file"]').hidden, false);
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    const error = app.form.querySelector('#insights-run-error');
    assert.equal(error.textContent, 'Browse to choose a trace file first.');
    assert.deepEqual(visibleStep(app.form), ['1'], 'Continue is blocked until a file is chosen');
  }

  {
    const app = boot(baseHandlers());
    await tick();
    const preset = app.form.querySelector('[data-preset="coding"]');
    preset.click();
    const wanted = {
      dimensions: preset.dataset.dimensions.split(' '),
      labels: preset.dataset.labels.split(' '),
      coding_labels: preset.dataset.codingLabels.split(' '),
    };
    for (const [name, values] of Object.entries(wanted)) {
      assert.deepEqual(checked(app.form, name).sort(), [...values].sort(), name + ' matches the preset exactly');
    }
    assert.equal(app.form.querySelector('input[name="preset"]').value, 'coding');
    app.form.querySelector('input[name="labels"][value="sentiment"]').click();
    assert.equal(app.form.querySelector('input[name="preset"]').value, '', 'a manual change clears the preset');
  }

  {
    const app = boot(baseHandlers());
    await tick();
    app.form.querySelector('[data-cq-open]').click();
    const editor = app.form.querySelector('[data-cq-editor]');
    assert.equal(editor.hidden, false);
    const kind = app.form.querySelector('[data-cq="kind"]');
    kind.value = 'score';
    kind.dispatchEvent({type: 'change', bubbles: true, target: kind});
    assert.equal(app.form.querySelector('[data-cq-criteria]').hidden, false);
    const fill = (name, text, criteria) => {
      app.form.querySelector('[data-cq="name"]').value = name;
      app.form.querySelector('[data-cq="text"]').value = text;
      app.form.querySelector('[data-cq="criteria"]').value = criteria;
      app.form.querySelector('[data-cq-add]').click();
    };
    const error = app.form.querySelector('[data-cq-error]');
    fill('needs_follow_up', 'Should a human follow up?', '1: a\n2: b\n3: c\n4: d');
    assert.equal(error.textContent, 'Add exactly five score criteria, one per line.');
    assert.equal(app.form.querySelector('input[name="custom_labels_json"]').value, '[]');
    fill('needs_follow_up', 'Should a human follow up?', '1: a\n2: b\n3: c\n4: d\n5: e');
    const saved = JSON.parse(app.form.querySelector('input[name="custom_labels_json"]').value);
    assert.deepEqual(saved.map(spec => spec.name), ['needs_follow_up']);
    assert.equal(saved[0].criteria.length, 5);
    assert.ok(app.form.querySelector('[data-custom="needs_follow_up"]'), 'the question shows as a chip');
    assert.equal(editor.hidden, true);
    app.form.querySelector('[data-cq-open]').click();
    fill('needs_follow_up', 'Again?', '');
    assert.equal(error.textContent, 'That question name is already in use.');
    fill('sentiment', 'Again?', '');
    assert.equal(error.textContent, 'That question name is already in use.');
    app.form.querySelector('[data-cq-cancel]').click();
    app.form.querySelector('[data-cq-remove="needs_follow_up"]').click();
    assert.equal(app.form.querySelector('input[name="custom_labels_json"]').value, '[]');
  }

  {
    const app = boot(baseHandlers());
    await tick();
    app.window.InsightsRunForm.draftQuestion(app.form, {name: 'about_refunds', kind: 'noul', text: 'Did the agent handle refunds well?'});
    assert.deepEqual(visibleStep(app.form), ['2'], 'a drafted question opens the analysis step');
    assert.equal(app.form.querySelector('[data-cq-editor]').hidden, false);
    assert.equal(app.form.querySelector('[data-cq="name"]').value, 'about_refunds');
    app.form.querySelector('[data-cq-add]').click();
    const added = JSON.parse(app.form.querySelector('input[name="custom_labels_json"]').value);
    assert.deepEqual(added.map(spec => spec.name), ['about_refunds']);
  }

  {
    const app = boot(baseHandlers());
    await tick();
    app.calls.length = 0;
    app.form.querySelector('#menu').dispatchEvent({type: 'facets:closed', bubbles: true});
    await tick();
    assert.equal(app.calls.length, 0, 'closing the menu without a change fetches nothing');
    app.form.querySelector('input[name="facet_agent_name"]').checked = true;
    app.form.querySelector('#menu').dispatchEvent({type: 'facets:closed', bubbles: true});
    await tick();
    const requests = app.calls.filter(call => call.url.startsWith('/insights/facets'));
    assert.equal(requests.length, 1, 'one refetch after a change');
    const params = new URLSearchParams(requests[0].url.split('?')[1]);
    assert.deepEqual(params.getAll('facet_agent_name'), ['support-bot']);
    assert.equal(params.get('window_days'), '7');
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/uploads': () => response(JSON.stringify({kind: 'finder', path: '/runs/.uploads/finder-1.json'}), {status: 201}),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    const input = app.form.querySelector('input[data-file]');
    input.files = [new File(['{}'], 'export.json', {type: 'application/json'})];
    input.dispatchEvent({type: 'change', bubbles: true, target: input});
    await tick();
    await tick();
    const traceFile = app.form.querySelector('input[name="trace_file"]');
    assert.equal(traceFile.value, '/runs/.uploads/finder-1.json');
    assert.equal(traceFile.dataset.kind, 'finder', 'the upload route says which kind of file it read');
    assert.ok(app.calls.some(call => call.url === '/insights/finder-preview'), 'a Finder export is checked before use');
    assert.equal(app.form.querySelector('[data-file-name]').value, 'export.json');
    assert.equal(app.form.querySelector('[data-file-status]').textContent, 'Finder export is ready.');
    const upload = app.calls.find(call => call.url === '/insights/uploads');
    assert.equal(upload.options.body.get('csrf'), 'token', "the upload carries the form's own token");
    assert.equal(upload.options.body.get('kind'), null, 'the browser no longer says what kind of file it is sending');
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/uploads': () => response(JSON.stringify({kind: 'snapshot', path: '/tmp/snap.json'}), {status: 201}),
      '/insights/snapshot-preview': () => response('<p>3 traces</p>'),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    const traceFile = app.form.querySelector('input[name="trace_file"]');
    traceFile.value = '/old/finder.json';
    traceFile.dataset.kind = 'finder';
    const input = app.form.querySelector('input[data-file]');
    input.files = [new File(['{}'], 'snap.json', {type: 'application/json'})];
    input.dispatchEvent({type: 'change', bubbles: true, target: input});
    await tick();
    await tick();
    assert.equal(traceFile.value, '/tmp/snap.json', 'a new upload replaces the earlier file');
    assert.equal(traceFile.dataset.kind, 'snapshot');
    assert.equal(app.form.querySelector('[data-file-status]').textContent, 'Trace snapshot is ready.');
    assert.ok(app.calls.some(call => call.url === '/insights/snapshot-preview'), 'a snapshot is measured');
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/files': () => response('<button type="button" data-recent-file data-path="/runs/.uploads/snapshot-kept.json" data-kind="snapshot" data-display-name="kept.json">kept.json</button>'),
      '/insights/snapshot-preview': () => response('<p>2 traces</p>'),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    await tick();
    app.form.querySelector('[data-recent-file]').click();
    await tick();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '/runs/.uploads/snapshot-kept.json');
    assert.equal(app.form.querySelector('[data-file-name]').value, 'kept.json');
    assert.ok(app.calls.some(call => call.url === '/insights/snapshot-preview'), 'a retained snapshot is measured before launch');
    assert.ok(!app.calls.some(call => call.url === '/insights/uploads'), 'choosing an existing file never uploads it again');
  }

  {
    const previews = [];
    const app = boot({
      ...baseHandlers(),
      '/insights/files': () => response('<button type="button" data-recent-file data-path="/runs/.uploads/snapshot.json" data-kind="snapshot" data-display-name="snapshot.json">snapshot.json</button>'),
      '/insights/snapshot-preview': (_url, options) => {
        previews.push(options.body);
        return response('<p>Measured</p>');
      },
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    await tick();
    app.form.querySelector('[data-recent-file]').click();
    await tick();
    assert.equal(previews.length, 1, 'the selected snapshot is measured once for its current settings');
    const cap = app.form.querySelector('input[name="trace_input_chars"]');
    cap.value = '250000';
    cap.dispatchEvent({type: 'input', bubbles: true, target: cap});
    await new Promise(resolve => setTimeout(resolve, 450));
    await tick();
    assert.equal(previews.length, 2, 'changing the character cap remeasures a selected snapshot');
    assert.equal(previews[1].get('trace_input_chars'), '250000');
    const label = app.form.querySelector('input[name="labels"]:checked');
    label.click();
    await new Promise(resolve => setTimeout(resolve, 450));
    await tick();
    assert.equal(previews.length, 3, 'changing a label remeasures a selected snapshot');
    assert.deepEqual(previews[2].getAll('labels'), checked(app.form, 'labels'));
    assert.deepEqual(previews[2].getAll('dimensions'), checked(app.form, 'dimensions'));
    assert.equal(previews[2].get('custom_labels_json'), '[]');
  }

  {
    let finishUpload;
    const app = boot({
      ...baseHandlers(),
      '/insights/files': () => response('<button type="button" data-recent-file data-path="/exports/kept.json" data-kind="finder" data-display-name="kept.json">kept.json</button>'),
      '/insights/uploads': () => new Promise(resolve => { finishUpload = resolve; }),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    await tick();
    const input = app.form.querySelector('input[data-file]');
    input.files = [new File(['{}'], 'new.json', {type: 'application/json'})];
    input.dispatchEvent({type: 'change', bubbles: true, target: input});
    await tick();
    app.form.querySelector('[data-recent-file]').click();
    finishUpload(response(JSON.stringify({kind: 'finder', path: '/runs/.uploads/new.json'}), {status: 201}));
    await tick();
    await tick();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '/exports/kept.json', 'a late upload cannot overwrite a newer recent-file choice');
    assert.equal(app.form.querySelector('[data-file-name]').value, 'kept.json');
  }

  {
    let finishPreview;
    const app = boot({
      ...baseHandlers(),
      '/insights/files': () => response('<button type="button" data-recent-file data-path="/runs/.uploads/snapshot.json" data-kind="snapshot" data-display-name="snapshot.json">snapshot.json</button>'
        + '<button type="button" data-recent-file data-path="/exports/finder.json" data-kind="finder" data-display-name="finder.json">finder.json</button>'),
      '/insights/snapshot-preview': () => new Promise(resolve => { finishPreview = resolve; }),
      '/insights/finder-preview': () => response('<p>Finder preview</p>'),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    await tick();
    const buttons = app.form.querySelectorAll('[data-recent-file]');
    buttons[0].click();
    await tick();
    buttons[1].click();
    finishPreview(response('<p>STALE SNAPSHOT</p>'));
    await tick();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '/exports/finder.json');
    assert.equal(app.form.querySelector('#insights-snapshot-preview').textContent, 'Finder preview', 'a late snapshot preview cannot overwrite the newer Finder preview');
  }

  {
    const pending = [];
    const app = boot({
      ...baseHandlers(),
      '/insights/files': () => response('<button type="button" data-recent-file data-path="/runs/.uploads/snapshot.json" data-kind="snapshot" data-display-name="snapshot.json">snapshot.json</button>'),
      '/insights/snapshot-preview': (_url, options) => new Promise(resolve => { pending.push({resolve, options}); }),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    await tick();
    app.form.querySelector('[data-recent-file]').click();
    await tick();
    const cap = app.form.querySelector('input[name="trace_input_chars"]');
    cap.value = '250000';
    cap.dispatchEvent({type: 'input', bubbles: true, target: cap});
    await new Promise(resolve => setTimeout(resolve, 450));
    assert.equal(pending.length, 2);
    pending[1].resolve(response('<p>CURRENT BUDGET</p>'));
    await tick();
    pending[0].resolve(response('<p>STALE BUDGET</p>'));
    await tick();
    assert.equal(app.form.querySelector('#insights-snapshot-preview').textContent, 'CURRENT BUDGET');
    assert.equal(pending[1].options.body.get('trace_input_chars'), '250000');
  }

  {
    let finishPreview;
    let previews = 0;
    const app = boot({
      ...baseHandlers(),
      '/insights/files': () => response('<button type="button" data-recent-file data-path="/exports/finder.json" data-kind="finder" data-display-name="finder.json">finder.json</button>'),
      '/insights/finder-preview': () => {
        if (++previews === 1) return new Promise(resolve => { finishPreview = resolve; });
        return response('<p>CURRENT FINDER</p>');
      },
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    await tick();
    app.form.querySelector('[data-recent-file]').click();
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('input[name="source"][value="file"]').click();
    app.form.querySelector('[data-recent-file]').click();
    await tick();
    finishPreview(response('<p>STALE FINDER</p>'));
    await tick();
    assert.equal(app.form.querySelector('#insights-snapshot-preview').textContent, 'CURRENT FINDER', 'source round trips cannot revive a cancelled Finder preview');
    assert.equal(app.form.querySelector('[data-file-name="file"]').value, 'finder.json');
    assert.equal(app.form.querySelector('[data-file-name="sessions"]').value, '');
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/files': () => response('unavailable', {status: 503}),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    await tick();
    assert.ok(app.form.querySelector('[data-retry-files]'), 'a recent-file failure has a visible retry action');
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/runs': () => response(fixtures.rejected, {status: 422}),
    });
    await tick();
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    assert.deepEqual(visibleStep(app.form), ['3']);
    const original = app.form;
    app.form.querySelector('[data-irf-start]').click();
    await tick();
    await tick();
    const replaced = app.document.getElementById('insights-new-form');
    assert.notEqual(replaced, original, 'the 422 response replaces the form');
    assert.deepEqual(visibleStep(replaced), ['3'], 'the user stays on the step they were on');
    const error = replaced.querySelector('#insights-run-error');
    assert.equal(error.hidden, false);
    assert.match(error.textContent, /Browse to choose a trace file first/);
    assert.ok(replaced.classList.contains('irf-ready'), 'the replacement is mounted');
    assert.equal(app.processed.includes(replaced), true);
    const post = app.calls.find(call => call.url === '/insights/runs');
    assert.equal(post.options.body.get('csrf'), 'token');
    assert.equal(post.options.body.get('mount'), 'page');
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/runs': (url, options) => {
        const form = app.form;
        assert.equal(form.getAttribute('aria-busy'), 'true', 'the dialog shows it is starting before the server answers');
        assert.equal(form.querySelector('[data-irf-start]').textContent, 'Starting run…');
        assert.equal(form.querySelector('[data-irf-back]').disabled, true);
        assert.equal(options.headers.Accept, 'application/json');
        const estimates = app.calls.filter(call => call.url.startsWith('/insights/new/plan'));
        assert.ok(estimates.length > 0);
        assert.ok(estimates.every(call => call.options.signal.aborted), 'Start drops every estimate request in flight');
        return started('/insights/run-1');
      },
    });
    await tick();
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    app.form.querySelector('[data-irf-start]').click();
    await tick();
    assert.equal(app.location.assigned, '/insights/run-1', 'a started run opens its page');
  }

  {
    const FULL = '<div data-part="estimate"><section>FULL ESTIMATE</section></div>'
      + '<div data-part="compact">full says 100 traces</div><div data-part="plan"><ol class="irf-stages"><li>Stage</li></ol></div>';
    const app = boot({
      ...baseHandlers(),
      '/insights/new/plan': url => response(url.includes('compact=1') ? 'compact says 100 traces' : FULL),
    });
    await tick();
    const compact = app.form.querySelector('#insights-run-compact');
    const planCalls = () => app.calls.filter(call => call.url.startsWith('/insights/new/plan'));
    assert.equal(planCalls().length, 1, 'the step bar line loads on mount');
    assert.ok(planCalls()[0].url.includes('compact=1'));
    await tick();
    assert.equal(compact.textContent, 'compact says 100 traces');

    app.calls.length = 0;
    const limit = app.form.querySelector('input[name="limit"]');
    limit.value = '50';
    limit.dispatchEvent({type: 'change', bubbles: true, target: limit});
    limit.value = '60';
    limit.dispatchEvent({type: 'change', bubbles: true, target: limit});
    await tick();
    assert.equal(planCalls().length, 0, 'nothing is requested before the debounce');
    await new Promise(resolve => setTimeout(resolve, 600));
    assert.equal(planCalls().length, 1, 'two quick changes make one compact request');
    assert.ok(planCalls()[0].url.includes('compact=1'));
    assert.equal(new URLSearchParams(planCalls()[0].url.split('?')[1]).get('limit'), '60');

    app.calls.length = 0;
    assert.equal(app.form.querySelector('.irf-review').hidden, true, 'the review panel stays hidden until a plan is requested');
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    await tick();
    assert.deepEqual(visibleStep(app.form), ['3']);
    assert.equal(app.form.querySelector('.irf-review').hidden, false);
    const full = planCalls().filter(call => !call.url.includes('compact=1'));
    assert.equal(full.length, 1, 'opening the review step loads the full estimate once');
    assert.match(app.form.querySelector('#insights-run-estimate').innerHTML, /FULL ESTIMATE/);
    assert.match(app.form.querySelector('#insights-run-plan').innerHTML, /Stage/);
    assert.equal(compact.textContent, 'full says 100 traces', 'the full response also refreshes the step bar line');

    app.calls.length = 0;
    const model = app.form.querySelector('#insights-run-models input');
    model.dispatchEvent({type: 'change', bubbles: true, target: model});
    await tick();
    await tick();
    assert.equal(planCalls().filter(call => !call.url.includes('compact=1')).length, 1, 'a model change reloads the full estimate');
  }

  {
    const [SESSION_A, SESSION_B] = fixtures.session_refs;
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/search': () => response(fixtures.sessions),
      '/insights/sessions/snapshot': () => response(
        JSON.stringify({path: '/runs/.uploads/snapshot-7.json', n_sessions: 2, bytes: 1234, failed: []}), {status: 201}),
      '/insights/snapshot-preview': () => response('<p>2 of 2 traces fit.</p>'),
      '/insights/runs': () => started('/insights/run-2'),
    });
    await tick();
    const rows = () => app.form.querySelectorAll('input[name="session"]');
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    assert.equal(app.form.querySelector('[data-source="sessions"]').hidden, false, 'the picker shows for that source');
    assert.equal(app.form.querySelector('[data-source="orq"]').hidden, true);
    assert.equal(app.form.querySelector('[data-source="file"]').hidden, true);

    app.form.querySelector('[data-irf-next]').click();
    await tick();
    assert.equal(app.form.querySelector('#insights-run-error').textContent, 'Select at least one session.');
    assert.deepEqual(visibleStep(app.form), ['1']);

    app.form.querySelector('input[name="session_text"]').value = 'refund';
    app.form.querySelector('[data-sessions-search]').click();
    await tick();
    await tick();
    const search = app.calls.find(call => call.url === '/insights/sessions/search');
    assert.equal(search.options.method, 'POST');
    assert.equal(search.options.body.get('csrf'), 'token', 'the search carries the form token');
    assert.equal(search.options.body.get('tz_offset'), String(new Date().getTimezoneOffset()));
    assert.equal(search.options.body.get('session_text'), 'refund');
    assert.match(search.options.body.get('session_tab'), /^[0-9a-f]{16}$/, 'the search names its tab');
    assert.deepEqual(search.options.body.getAll('session_source').sort(), ['claude-code', 'claude-desktop', 'codex', 'omp']);
    assert.deepEqual(search.options.body.getAll('selected'), []);
    assert.equal(rows().length, 2, 'the results replace the list');
    assert.equal(app.form.querySelector('#insights-sessions').getAttribute('aria-busy'), 'false');

    app.form.querySelector('[data-sessions-all]').click();
    assert.deepEqual(checked(app.form, 'session').sort(), [SESSION_A, SESSION_B].sort(), 'select-all checks every row');
    assert.equal(app.form.querySelector('[data-sessions-selected]').textContent, '2 selected');

    app.form.querySelector('[data-irf-next]').click();
    await tick();
    await tick();
    await tick();
    const snapshot = app.calls.find(call => call.url === '/insights/sessions/snapshot');
    assert.equal(snapshot.options.body.get('csrf'), 'token');
    assert.deepEqual(snapshot.options.body.getAll('session').sort(), [SESSION_A, SESSION_B].sort());
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '/runs/.uploads/snapshot-7.json');
    assert.equal(app.form.querySelector('input[name="trace_file"]').dataset.kind, 'snapshot');
    assert.equal(app.form.querySelector('[data-file-name="sessions"]').value, '2 local sessions');
    assert.deepEqual(visibleStep(app.form), ['2'], 'the frozen selection moves on to the next step');

    const cap = app.form.querySelector('input[name="trace_input_chars"]');
    cap.value = '250000';
    cap.dispatchEvent({type: 'input', bubbles: true, target: cap});
    await new Promise(resolve => setTimeout(resolve, 450));
    await tick();
    const sessionPreviews = app.calls.filter(call => call.url === '/insights/snapshot-preview');
    assert.equal(sessionPreviews.length, 2, 'budget changes remeasure frozen session snapshots too');
    assert.equal(sessionPreviews[1].options.body.get('snapshot_path'), '/runs/.uploads/snapshot-7.json');
    assert.equal(sessionPreviews[1].options.body.get('trace_input_chars'), '250000');

    app.form.querySelector('[data-irf-next]').click();
    await tick();
    await tick();
    assert.deepEqual(visibleStep(app.form), ['3']);
    const limited = url => [...new URLSearchParams(url.split('?')[1]).keys()].filter(key => /^(session|selected)/.test(key));
    const planCalls = app.calls.filter(call => call.url.startsWith('/insights/new/plan'));
    assert.ok(planCalls.length > 0);
    planCalls.forEach(call => assert.deepEqual(limited(call.url), [], 'the plan request carries no session fields'));
    const lastPlan = new URLSearchParams(planCalls[planCalls.length - 1].url.split('?')[1]);
    assert.equal(lastPlan.get('trace_file'), '/runs/.uploads/snapshot-7.json');
    assert.equal(lastPlan.get('source'), 'sessions');

    app.form.querySelector('[data-irf-start]').click();
    await tick();
    await tick();
    const start = app.calls.find(call => call.url === '/insights/runs');
    assert.deepEqual([...start.options.body.keys()].filter(key => /^(session|selected)/.test(key)), [], 'the run request carries no session fields');
    assert.equal(start.options.body.get('source_name'), '2 local sessions');
    assert.equal(start.options.body.get('trace_file'), '/runs/.uploads/snapshot-7.json');

    app.form.querySelector('[data-irf-back]').click();
    app.form.querySelector('[data-irf-back]').click();
    rows()[0].click();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '', 'changing a selection drops the frozen snapshot');
    assert.equal(app.form.querySelector('[data-sessions-selected]').textContent, '1 selected');
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/uploads': () => response(JSON.stringify({kind: 'snapshot', path: '/runs/.uploads/snapshot-9.json'}), {status: 201}),
      '/insights/snapshot-preview': () => response('<p>3 of 3 traces fit.</p>'),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    const input = app.form.querySelector('input[data-file]');
    input.files = [new File(['{}'], 'traces.json', {type: 'application/json'})];
    input.dispatchEvent({type: 'change', bubbles: true, target: input});
    await tick();
    await tick();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '/runs/.uploads/snapshot-9.json');

    app.form.querySelector('input[name="source"][value="sessions"]').click();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '', 'the uploaded file is not the sessions selection');
    assert.equal(app.form.querySelector('[data-file-name="file"]').value, '', 'nor is its name shown again');
    assert.equal(app.form.querySelector('#insights-snapshot-preview').textContent, '');
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    assert.equal(app.form.querySelector('#insights-run-error').textContent, 'Select at least one session.');
    assert.deepEqual(visibleStep(app.form), ['1'], 'Continue is blocked with nothing ticked');

    app.form.querySelector('input[name="source"][value="file"]').click();
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    assert.equal(app.form.querySelector('#insights-run-error').textContent, 'Browse to choose a trace file first.');
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/uploads': () => response(JSON.stringify({kind: 'finder', path: '/runs/.uploads/finder-9.json'}), {status: 201}),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    const input = app.form.querySelector('input[data-file]');
    input.files = [new File(['{}'], 'export.json', {type: 'application/json'})];
    input.dispatchEvent({type: 'change', bubbles: true, target: input});
    await tick();
    await tick();
    assert.equal(app.form.querySelector('input[name="trace_file"]').dataset.kind, 'finder');

    app.form.querySelector('input[name="source"][value="sessions"]').click();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '', 'a Finder export is not the sessions selection either');
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    assert.equal(app.form.querySelector('#insights-run-error').textContent, 'Select at least one session.');
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/search': () => response(fixtures.sessions),
      '/insights/sessions/snapshot': () => response(
        JSON.stringify({path: '/runs/.uploads/snapshot-7.json', n_sessions: 2, bytes: 10, failed: []}), {status: 201}),
      '/insights/snapshot-preview': () => response('<p>fits</p>'),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('[data-sessions-search]').click();
    await tick();
    await tick();
    app.form.querySelector('[data-sessions-all]').click();
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    await tick();
    await tick();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '/runs/.uploads/snapshot-7.json');
    assert.equal(app.form.querySelector('[data-file-name="sessions"]').value, '2 local sessions');

    app.form.querySelector('[data-irf-back]').click();
    app.form.querySelector('input[name="source"][value="file"]').click();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '', 'the frozen sessions are not a trace file');
    assert.equal(app.form.querySelector('[data-file-name="file"]').value, '');
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    assert.equal(app.form.querySelector('#insights-run-error').textContent, 'Browse to choose a trace file first.');
    assert.deepEqual(visibleStep(app.form), ['1'], 'Continue is blocked with no file');

    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    await tick();
    await tick();
    assert.equal(app.calls.filter(call => call.url === '/insights/sessions/snapshot').length, 2, 'returning to sessions freezes the selection again');
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/search': () => response(fixtures.sessions),
      '/insights/sessions/snapshot': () => response(
        JSON.stringify({path: '/runs/.uploads/snapshot-8.json', n_sessions: 1, bytes: 10, failed: []}), {status: 201}),
      '/insights/snapshot-preview': () => response('<p>fits</p>'),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('[data-sessions-search]').click();
    await tick();
    await tick();
    app.form.querySelectorAll('input[name="session"]')[0].click();
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    await tick();
    await tick();
    assert.equal(app.form.querySelector('[data-file-name="sessions"]').value, '1 local session', 'one session is singular');
  }

  {
    const app = boot(baseHandlers());
    await tick();
    const from = app.form.querySelector('input[name="session_from"]').value;
    const to = app.form.querySelector('input[name="session_to"]').value;
    assert.match(from, /^\d{4}-\d{2}-\d{2}$/, 'the dates are filled in the browser');
    assert.match(to, /^\d{4}-\d{2}-\d{2}$/);
    assert.equal((Date.parse(to) - Date.parse(from)) / 86400000, 6, 'six days ago through today');
  }

  {
    let release;
    const gate = new Promise(resolve => { release = resolve; });
    let posts = 0;
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/search': () => response(fixtures.sessions),
      '/insights/snapshot-preview': () => response('<p>fits</p>'),
      '/insights/sessions/snapshot': async () => {
        posts += 1;
        if (posts === 1) await gate;
        return response(JSON.stringify({path: '/runs/.uploads/snapshot-' + posts + '.json', n_sessions: 1, bytes: 1, failed: []}), {status: 201});
      },
    });
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('[data-sessions-search]').click();
    await tick();
    await tick();
    app.form.querySelector('[data-sessions-all]').click();
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    app.form.querySelectorAll('input[name="session"]')[0].click();
    release();
    await tick();
    await tick();
    await tick();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '', 'a stale freeze result is discarded');
    assert.deepEqual(visibleStep(app.form), ['1'], 'the form stays on step 1');
    assert.match(app.form.querySelector('#insights-run-error').textContent, /selection changed/);
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    await tick();
    await tick();
    assert.equal(posts, 2, 'the next Continue freezes the new selection again');
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '/runs/.uploads/snapshot-2.json');
    assert.deepEqual(visibleStep(app.form), ['2']);
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/search': () => response(fixtures.sessions),
      '/insights/sessions/snapshot': () => response('<html>Bad gateway</html>', {status: 502}),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('[data-sessions-search]').click();
    await tick();
    await tick();
    app.form.querySelector('[data-sessions-all]').click();
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    await tick();
    assert.equal(app.form.querySelector('#insights-run-error').textContent, 'Could not prepare the selected sessions.');
    assert.deepEqual(visibleStep(app.form), ['1']);
  }
  {
    let release;
    let started;
    const gate = new Promise(resolve => { release = resolve; });
    const requestStarted = new Promise(resolve => { started = resolve; });
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/search': async () => {
        started();
        await gate;
        return response(fixtures.sessions);
      },
    });
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('[data-sessions-search]').click();
    await requestStarted;
    app.form.querySelector('input[name="source"][value="file"]').click();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    release();
    await tick();
    await tick();
    assert.equal(app.form.querySelectorAll('input[name="session"]').length, 0, 'a stale search cannot replace the current session results');
    assert.equal(app.form.querySelector('#insights-sessions').getAttribute('aria-busy'), 'false');
    assert.notEqual(app.form.querySelector('[data-sessions-status]').textContent, 'Searching local sessions…');
  }

  {
    let release;
    let started;
    const gate = new Promise(resolve => { release = resolve; });
    const requestStarted = new Promise(resolve => { started = resolve; });
    const app = boot({
      ...baseHandlers(),
      '/insights/uploads': async () => {
        started();
        await gate;
        return response(JSON.stringify({kind: 'snapshot', path: '/runs/.uploads/stale-file.json'}), {status: 201});
      },
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    const input = app.form.querySelector('input[data-file]');
    input.files = [new File(['{}'], 'traces.json', {type: 'application/json'})];
    input.dispatchEvent({type: 'change', bubbles: true, target: input});
    await requestStarted;
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('input[name="source"][value="file"]').click();
    release();
    await tick();
    await tick();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '', 'a late upload stays discarded after switching away and back');
    assert.equal(app.form.querySelector('[data-file-name="file"]').value, '');
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '', 'the stale upload does not leak into the Local sessions tab');
    assert.equal(app.form.querySelector('[data-file-name="sessions"]').value, '');
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    assert.equal(app.form.querySelector('#insights-run-error').textContent, 'Select at least one session.');
  }

  {
    let release;
    let started;
    let posts = 0;
    const gate = new Promise(resolve => { release = resolve; });
    const requestStarted = new Promise(resolve => { started = resolve; });
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/search': () => response(fixtures.sessions),
      '/insights/sessions/snapshot': async () => {
        posts += 1;
        if (posts === 1) {
          started();
          await gate;
          return response(JSON.stringify({path: '/runs/.uploads/stale-sessions.json', n_sessions: 2, bytes: 20, failed: []}), {status: 201});
        }
        return response(JSON.stringify({path: '/runs/.uploads/fresh-sessions.json', n_sessions: 2, bytes: 20, failed: []}), {status: 201});
      },
      '/insights/snapshot-preview': () => response('<p>fits</p>'),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('[data-sessions-search]').click();
    await tick();
    await tick();
    app.form.querySelector('[data-sessions-all]').click();
    app.form.querySelector('[data-irf-next]').click();
    await requestStarted;
    app.form.querySelector('input[name="source"][value="file"]').click();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    release();
    await tick();
    await tick();
    await tick();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '', 'a freeze response stays stale after switching away and back');
    assert.deepEqual(visibleStep(app.form), ['1']);
    app.form.querySelector('[data-irf-next]').click();
    await tick();
    await tick();
    await tick();
    assert.equal(posts, 2, 'Continue freezes the current selection after the cancelled request');
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '/runs/.uploads/fresh-sessions.json');
    assert.deepEqual(visibleStep(app.form), ['2']);
  }

  {
    let release;
    let started;
    const gate = new Promise(resolve => { release = resolve; });
    const requestStarted = new Promise(resolve => { started = resolve; });
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/search': () => response(fixtures.sessions),
      '/insights/sessions/snapshot': async () => {
        started();
        await gate;
        return response(JSON.stringify({path: '/runs/.uploads/stale-sessions.json', n_sessions: 2, bytes: 20, failed: []}), {status: 201});
      },
      '/insights/uploads': () => response(JSON.stringify({kind: 'snapshot', path: '/runs/.uploads/file-owner.json'}), {status: 201}),
      '/insights/snapshot-preview': () => response('<p>fits</p>'),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('[data-sessions-search]').click();
    await tick();
    await tick();
    app.form.querySelector('[data-sessions-all]').click();
    app.form.querySelector('[data-irf-next]').click();
    await requestStarted;
    app.form.querySelector('input[name="source"][value="file"]').click();
    const input = app.form.querySelector('input[data-file]');
    input.files = [new File(['{}'], 'owned-file.json', {type: 'application/json'})];
    input.dispatchEvent({type: 'change', bubbles: true, target: input});
    await tick();
    await tick();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '/runs/.uploads/file-owner.json');
    release();
    await tick();
    await tick();
    assert.equal(app.form.querySelector('input[name="trace_file"]').value, '/runs/.uploads/file-owner.json', 'a late freeze cannot replace a file owned by the active tab');
    assert.equal(app.form.querySelector('[data-file-name="file"]').value, 'owned-file.json');
    assert.equal(app.form.querySelector('[data-file-name="sessions"]').value, '');
    assert.deepEqual(visibleStep(app.form), ['1'], 'the stale freeze cannot advance the form');
  }
  {
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/search': () => response(fixtures.sessions),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('[data-session-preset="all"]').click();
    app.form.querySelector('input[name="source"][value="file"]').click();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    assert.equal(app.form.querySelector('input[name="session_from"]').value, '', 'All dates clears the lower bound');
    assert.equal(app.form.querySelector('input[name="session_to"]').value, '', 'All dates clears the upper bound after tab switches');
    app.form.querySelector('[data-sessions-search]').click();
    await tick();
    const search = app.calls.find(call => call.url === '/insights/sessions/search');
    const body = new URLSearchParams(search.options.body);
    assert.equal(body.get('session_from'), '');
    assert.equal(body.get('session_to'), '');
  }

  {
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/search': () => response(fixtures.sessions),
    });
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    const from = app.form.querySelector('input[name="session_from"]');
    const to = app.form.querySelector('input[name="session_to"]');
    from.value = '2026-09-01';
    to.value = '2026-09-12';
    from.dispatchEvent({type: 'input', bubbles: true, target: from});
    to.dispatchEvent({type: 'change', bubbles: true, target: to});
    app.form.querySelector('[data-sessions-search]').click();
    await tick();
    const search = app.calls.find(call => call.url === '/insights/sessions/search');
    const body = new URLSearchParams(search.options.body);
    assert.equal(body.get('session_from'), '2026-09-01');
    assert.equal(body.get('session_to'), '2026-09-12');
  }

  {
    const directoryResult = path => ({
      path, parent: '/typed', breadcrumbs: [{name: 'root', path: '/'}, {name: 'typed', path: '/typed'}],
      directories: [{name: '<unsafe> \"folder\" & more', path: '/typed/<unsafe> \"folder\" & more'}],
      offset: 0, limit: 200, has_more: false,
    });
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/directories': (_url, options) => {
        const request = new URLSearchParams(options.body);
        return response(JSON.stringify(directoryResult(request.get('path') || '/home/user')));
      },
    });
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    const project = app.form.querySelector('input[name="session_project_dir"]');
    project.value = '/typed';
    app.form.querySelector('[data-folder-open]').click();
    await tick();
    await tick();
    const folder = app.form.querySelectorAll('[data-folder-nav]').find(button => button.dataset.path.indexOf('/typed/<unsafe>') === 0);
    assert.ok(folder, 'folder names and paths containing markup characters remain usable');
    folder.click();
    await tick();
    await tick();
    app.form.querySelector('[data-folder-use]').click();
    assert.equal(project.value, '/typed/<unsafe> "folder" & more');
    assert.equal(app.form.querySelector('[data-folder-browser]').hidden, true);

    project.value = '/keep-this-filter';
    app.form.querySelector('[data-folder-open]').click();
    await tick();
    await tick();
    app.form.querySelector('[data-folder-cancel]').click();
    assert.equal(project.value, '/keep-this-filter', 'cancelling leaves the typed path unchanged');
  }

  {
    let release;
    let started;
    const gate = new Promise(resolve => { release = resolve; });
    const requestStarted = new Promise(resolve => { started = resolve; });
    const app = boot({
      ...baseHandlers(),
      '/insights/sessions/directories': async () => {
        started();
        await gate;
        return response(JSON.stringify({
          path: '/late', parent: null, breadcrumbs: [{name: '/', path: '/'}],
          directories: [{name: 'Late result', path: '/late/result'}], offset: 0, limit: 200, has_more: false,
        }));
      },
    });
    await tick();
    app.form.querySelector('input[name="source"][value="sessions"]').click();
    app.form.querySelector('[data-folder-open]').click();
    await requestStarted;
    app.form.querySelector('input[name="source"][value="file"]').click();
    release();
    await tick();
    await tick();
    assert.equal(app.form.querySelector('[data-folder-browser]').hidden, true, 'switching sources closes the folder browser');
    assert.equal(app.form.querySelector('[data-folder-list]').textContent, 'Loading folders…', 'a late listing cannot update the closed browser');
  }

  {
    let finishEstimate;
    let estimates = 0;
    const app = boot({
      ...baseHandlers(),
      '/insights/new/plan': () => {
        if (++estimates === 1) return new Promise(resolve => { finishEstimate = resolve; });
        return response('CURRENT SOURCE ESTIMATE');
      },
    });
    await tick();
    app.form.querySelector('input[name="source"][value="file"]').click();
    app.form.querySelector('input[name="source"][value="orq"]').click();
    finishEstimate(response('STALE SOURCE ESTIMATE'));
    await tick();
    assert.notEqual(app.form.querySelector('#insights-run-compact').textContent, 'STALE SOURCE ESTIMATE', 'an estimate from before a source round trip stays stale');
  }
}

main().catch(error => {
  console.error(error);
  process.exit(1);
});
