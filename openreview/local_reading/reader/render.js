const fs = require('fs');
const md = require('markdown-it')({ html: false, linkify: true }).use(
  require('@vscode/markdown-it-katex').default,
  { throwOnError: false, enableFencedBlocks: true, trust: false },
);
const esc = md.utils.escapeHtml;
const path = require('node:path');
const assets = path.join(process.argv[2], 'assets');
const katex = path.join(path.dirname(require.resolve('katex/package.json')));
fs.mkdirSync(assets, { recursive: true });
fs.copyFileSync(path.join(katex, 'LICENSE'), path.join(assets, 'KaTeX-LICENSE.txt'));
fs.copyFileSync(path.join(katex, 'dist/katex.min.css'), path.join(assets, 'katex.min.css'));
fs.cpSync(path.join(katex, 'dist/fonts'), path.join(assets, 'fonts'), { recursive: true });
function render(root) {
  const d = JSON.parse(
    fs.readFileSync(root + '/index.html', 'utf8').match(/id="papers-data">([^<]+)<\/script>/)[1],
  );
  if (
    !/^(ICLR|NeurIPS|ICML) [0-9]{4}$/.test(d.name) ||
    d.rows.some((r) => !/^[A-Za-z0-9_-]{1,64}$/.test(r.id))
  )
    throw Error('Invalid index');
  if (d.collection === 'top-rated') d.name += ' · 高分论文';
  let n = 0,
    err = 0;
  for (const row of d.rows) {
    const dir = root + '/papers/' + row.id + '/';
    const all = {};
    if (row.full) all.explanation = '讲解';
    if (row.bio) all.authors = '作者简介';
    for (const [kind, label] of Object.entries(all)) {
      const nav = Object.keys(all)
        .filter((k) => k !== kind)
        .map((k) => '<a href="' + k + '.html">' + all[k] + '</a>')
        .join('');
      const text = fs.readFileSync(dir + kind + '.md', 'utf8');
      const html = md.render(text);
      if (html.includes('katex-error')) {
        console.log(row.id, 'error');
        err++;
      }
      const title = label + ' · ' + esc(row.title);
      fs.writeFileSync(
        dir + kind + '.html',
        `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self' file: 'unsafe-inline'; font-src 'self' file:; base-uri 'none'"><title>${title}</title><link rel="stylesheet" href="../../assets/katex.min.css"><link rel="stylesheet" href="../../assets/notes.css"></head><body><main><nav><strong>${d.name}　/　${label}　·　${row.id}</strong><a href="${row.full ? row.id + '.pdf' : 'byline-excerpt.pdf'}" target="_blank" rel="noopener">${row.full ? 'PDF' : '署名摘录'}</a>${nav}<a href="${kind}.md" download>Markdown ↓</a><a href="../../index.html#paper-${row.id}">论文库</a></nav>${kind === 'authors' ? '<h1>' + esc(row.title) + '</h1>' : ''}${html}</main></body></html>`,
      );
      n++;
    }
  }
  console.log('Rendered', n, 'notes. Notes with math warnings:', err);
}
render(process.argv[2]);
