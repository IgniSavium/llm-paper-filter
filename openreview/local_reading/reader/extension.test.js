const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const os = require('node:os');
const vm = require('node:vm');

test('the index keeps its group and opens only the selected local files', async (t) => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'reader-'));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  const dir = path.join(root, 'papers', 'sample');
  await fs.mkdir(dir, { recursive: true });
  for (const name of ['authors.md', 'explanation.md', 'sample.pdf']) {
    await fs.writeFile(path.join(dir, name), 'test');
  }
  const index = path.join(root, 'index.html');
  const data = {
    name: 'ICLR 2027',
    collection: 'top-rated',
    rows: [{ id: 'sample', full: true, bio: true, title: 'Example' }],
  };
  await fs.writeFile(
    index,
    '<script type="application/json" id="papers-data">' + JSON.stringify(data) + '</script>',
  );
  const commands = [];
  let open,
    send,
    placement = 'activeGroup';
  const panel = {
    active: true,
    viewColumn: 1,
    onDidDispose() {},
    webview: {
      onDidReceiveMessage(cb) {
        send = cb;
      },
    },
  };
  const vscode = {
    Uri: { file: (name) => name },
    ViewColumn: { Active: -1 },
    commands: {
      registerCommand(id, cb) {
        open = cb;
      },
      executeCommand(...args) {
        commands.push(args);
      },
    },
    workspace: { getConfiguration: () => ({ get: () => placement }) },
    window: { createWebviewPanel: () => panel, showErrorMessage: assert.fail },
  };
  const extensionPath = path.join(__dirname, 'ext');
  const exports = {};
  vm.runInNewContext(await fs.readFile(path.join(extensionPath, 'extension.js'), 'utf8'), {
    require: (id) => (id === 'vscode' ? vscode : require(id)),
    exports,
  });
  const stars = new Map();
  exports.activate({
    extensionPath,
    subscriptions: [],
    globalState: {
      get: (k, fallback) => stars.get(k) || fallback,
      update: (k, v) => stars.set(k, v),
    },
  });
  await open({ scheme: 'file', fsPath: index });
  assert.match(panel.webview.html, /"collection":"top-rated"/);
  await send({ id: 'sample', kind: 'star', on: true });
  assert.equal(stars.get('stars.ICLR 2027 · Top Rated')[0], 'sample');
  panel.viewColumn = 3;
  for (const kind of ['authors', 'explanation', 'pdf']) {
    placement = 'sideGroup';
    await send({ id: 'sample', kind });
    const [cmd, file, view, options] = commands.pop();
    assert.equal(cmd, 'vscode.openWith');
    assert.equal(path.basename(file), kind === 'pdf' ? 'sample.pdf' : kind + '.md');
    assert.equal(view, kind === 'pdf' ? 'vscode.pdfPreview' : 'vscode.markdown.preview.editor');
    assert.equal(options.viewColumn, 3);
    assert.equal(options.preview, false);
  }
  placement = 'activeGroup';
  await send({ id: 'sample', kind: 'pdf' });
  assert.equal(commands.pop()[0], 'workbench.action.browser.open');
  await send({ id: '../unknown', kind: 'explanation' });
  assert.equal(commands.length, 0);
});
