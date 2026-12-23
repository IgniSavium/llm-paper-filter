'use strict';
const v = require('vscode'),
  fs = require('node:fs/promises'),
  path = require('node:path');
const { pathToFileURL } = require('node:url');
const execute = v.commands.executeCommand;
const panels = new Map();
const fail = (e) => v.window.showErrorMessage('Paper Library · ' + e.message);
async function show(ctx, uri) {
  if (!uri) {
    const roots = (v.workspace.workspaceFolders || []).filter((w) => w.uri.scheme === 'file');
    const options = [];
    for (const r of roots) {
      const u = v.Uri.joinPath(r.uri, 'index.html');
      try {
        await fs.access(u.fsPath);
        options.push(u);
      } catch {}
    }
    uri =
      options.length === 1
        ? options[0]
        : (
            await v.window.showOpenDialog({
              canSelectMany: false,
              filters: { 论文库: ['html'] },
              openLabel: '打开 index.html',
            })
          )?.[0];
  }
  if (!uri) return;
  if (uri.scheme !== 'file' || path.basename(uri.fsPath) !== 'index.html')
    throw Error('请选择本地的 index.html。');
  const root = await fs.realpath(path.dirname(uri.fsPath));
  if (panels.has(root)) {
    const existing = panels.get(root);
    existing.reveal(existing.viewColumn);
    return;
  }
  const raw = await fs.readFile(uri.fsPath, 'utf8');
  const part = raw.match(/<script type="application\/json" id="papers-data">([^<]+)<\/script>/);
  if (!part) throw Error('请先解压，再选择会议论文库中的 index.html。');
  const data = JSON.parse(part[1]);
  if (!/^(ICLR|NeurIPS|ICML) [0-9]{4}$/.test(data.name) || !Array.isArray(data.rows))
    throw Error('论文目录无效。');
  const allow = new Map(
    data.rows
      .filter((r) => typeof r.id === 'string' && /^[A-Za-z0-9_-]{1,64}$/.test(r.id))
      .map((r) => [r.id, r]),
  );
  if (!allow.size || allow.size !== data.rows.length) throw Error('论文编号无效或重复。');
  const rated = data.name === 'ICLR 2027' && data.collection === 'top-rated';
  const label = data.name + (rated ? ' · Top Rated' : '');
  const key = 'stars.' + label;
  data.stars = ctx.globalState.get(key, []);
  const html = await fs.readFile(path.join(ctx.extensionPath, 'template.html'), 'utf8');
  const panel = v.window.createWebviewPanel('offlinePapers.index', label, v.ViewColumn.Active, {
    enableScripts: true,
    localResourceRoots: [],
    retainContextWhenHidden: true,
  });
  panels.set(root, panel);
  panel.onDidDispose(() => panels.delete(root));
  panel.webview.onDidReceiveMessage(async (m) => {
    try {
      const r = allow.get(m?.id);
      if (!r) return;
      if (m.kind === 'star') {
        const set = new Set(ctx.globalState.get(key, []));
        if (m.on) set.add(r.id);
        else set.delete(r.id);
        await ctx.globalState.update(key, [...set]);
        return;
      }
      const file = {
        pdf: r.full ? r.id + '.pdf' : 'byline-excerpt.pdf',
        explanation: r.full && 'explanation.md',
        authors: r.bio && 'authors.md',
      }[m.kind];
      if (typeof file !== 'string') return;
      const dest = await fs.realpath(path.join(root, 'papers', r.id, file));
      if (path.relative(root, dest) !== path.join('papers', r.id, file)) throw Error('文件路径无效。');
      const note = v.Uri.file(dest);
      // Follow the index if the user moved it to another group.
      const options = { viewColumn: panel.viewColumn ?? v.ViewColumn.Active, preview: false };
      if (file.endsWith('.pdf')) {
        // The browser command has no explicit column and may be configured to split.
        const placement = v.workspace
          .getConfiguration('workbench.browser')
          .get('newTabPlacement', 'activeGroup');
        if (panel.active && placement === 'activeGroup') {
          try {
            await execute('workbench.action.browser.open', { url: pathToFileURL(dest).href });
            return;
          } catch {} // Older versions can still open the PDF with the built-in viewer.
        }
        await execute('vscode.openWith', note, 'vscode.pdfPreview', options);
      } else
        await execute(
          'vscode.openWith',
          note,
          m.source ? 'default' : 'vscode.markdown.preview.editor',
          options,
        );
    } catch (e) {
      fail(e);
    }
  });
  panel.webview.html = html.replace('@@DATA@@', () => JSON.stringify(data).replace(/</g, '\\u003c'));
}
exports.activate = (ctx) =>
  ctx.subscriptions.push(
    v.commands.registerCommand('offlinePapers.open', (u) => show(ctx, u).catch(fail)),
  );
