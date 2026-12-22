// Run with the Integrated Browser's runPlaywrightCode, with `page` bound to the
// authenticated Master Notebook. First execute the notebook's documented runtime
// prerequisites, speech check, and spoken end-to-end cell. No token is stored here.
// The speech/web chapters review the real run completed before filming; the
// dataset-derived internal example is rerun live during this same recording.
// Publication notes: this script was recorded against the author's local Master notebook, where the two
// cells below were at indices 240 and 242; in the branch Master they are at 239 and 241 (the script checks
// the cell ids and throws otherwise). Only the local output folder below was replaced by a placeholder.
const storage = '<output folder>';
if (await page.evaluate(() => document.visibilityState) !== 'visible') {
  throw new Error('Reveal the notebook browser before recording.');
}
await page.setViewportSize({ width: 1280, height: 850 });
await page.addStyleTag({ content:
  '.jp-RenderedHTMLCommon table pre{max-height:100px;max-width:360px;overflow:auto;white-space:pre-wrap}' +
  '.jp-RenderedHTMLCommon td{max-width:360px;overflow-wrap:anywhere}' +
  '.jp-RenderedHTMLCommon h3{font-size:21px}.jp-RenderedHTMLCommon table{font-size:13px}'
});
const spoken = page.locator('.jp-Cell').nth(240);
const internal = page.locator('.jp-Cell').nth(242);
const heading = (cell, n) => cell.getByRole('heading', { name: new RegExp('^Step ' + n + ' ') });
const tableWith = (cell, name) => cell.getByRole('columnheader', { name, exact: true })
  .locator('xpath=ancestor::table');
const reveal = async (locator) => {
  await locator.evaluate(element => element.scrollIntoView({ block: 'start', behavior: 'instant' }));
  await page.waitForTimeout(300);
};
const revealVerdict = async (cell) => {
  const table = tableWith(cell, 'Verdict Layer');
  await reveal(table);
  await table.locator('td').first().locator('pre').evaluate(pre => {
    const line = pre.textContent.split('\n').findIndex(text => text.includes('factual_verdict'));
    const height = parseFloat(getComputedStyle(pre).lineHeight) || 16;
    pre.scrollTop = Math.max(0, (line - 1) * height);
  });
};
await page.evaluate(async () => {
  const app = window.jupyterapp, panel = app.shell.currentWidget;
  if (panel.content.widgets[240].model.id !== 'spoken-end-to-end-run' ||
      panel.content.widgets[242].model.id !== 'internal-end-to-end-run') {
    throw new Error('Unexpected notebook cells: do not record a different notebook.');
  }
  panel.content.notebookConfig = {
    ...panel.content.notebookConfig, windowingMode: 'none', maxNumberOutputs: 1000
  };
  for (const index of [240, 242]) {
    panel.content.activeCellIndex = index;
    await app.commands.execute('notebook:disable-output-scrolling');
  }
  panel.content.activeCellIndex = 242;
  await app.commands.execute('notebook:clear-cell-output');
});
await reveal(internal.locator('.jp-InputArea'));
const viewport = await page.evaluate(() => ({ width: innerWidth, height: innerHeight }));
const even = n => Math.max(2, Math.floor(n / 2) * 2);
const scale = Math.min(1, 1280 / viewport.width);
await page.screencast.start({
  path: storage + '\\arabic-pipeline-end-to-end.webm',
  size: { width: even(viewport.width * scale), height: even(viewport.height * scale) }
});
let result;
try {
  await page.screencast.showActions();
  await page.screencast.showChapter('Real notebook: start the internal analysis LIVE');
  await page.evaluate(() => {
    window.__recordedInternalRun = { done: false };
    window.jupyterapp.commands.execute('notebook:run-cell').then(
      ok => { window.__recordedInternalRun = { done: true, ok }; },
      error => { window.__recordedInternalRun = { done: true, error: String(error) }; }
    );
  });
  await page.waitForTimeout(1000);
  await page.screencast.showChapter('Speech/web results: real run completed just before filming');
  await reveal(heading(spoken, 1));
  await page.waitForTimeout(2500);
  await reveal(tableWith(spoken, 'ASR and input metadata'));
  await tableWith(spoken, 'ASR and input metadata').locator('pre').last().evaluate(pre => {
    const line = pre.textContent.split('\n').findIndex(text => text.includes('selected_asr_backend'));
    const height = parseFloat(getComputedStyle(pre).lineHeight) || 16;
    pre.scrollTop = Math.max(0, line * height);
  });
  await page.waitForTimeout(2500);
  await page.screencast.showChapter('Supervisor coverage decision: external research required');
  await reveal(heading(spoken, 3));
  await page.waitForTimeout(2200);
  await page.screencast.showChapter('Actual DDGS queries and retry results');
  await reveal(heading(spoken, 4));
  await page.waitForTimeout(1700);
  await reveal(tableWith(spoken, 'attempt').last());
  await page.waitForTimeout(2000);
  await page.screencast.showChapter('Real source links and page-extraction failures');
  const failed = spoken.getByRole('cell', { name: 'FETCH_FAILED', exact: true });
  if (await failed.count()) {
    await reveal(failed.first().locator('xpath=ancestor::table'));
  } else {
    await reveal(heading(spoken, 5));
  }
  await page.waitForTimeout(2700);
  await page.screencast.showChapter('Verbatim passages and actual relevance scores');
  await reveal(tableWith(spoken, 'ranking score'));
  await tableWith(spoken, 'ranking score').evaluate(table => {
    const column = [...table.querySelectorAll('th')].find(th => th.textContent === 'source');
    if (column) table.parentElement.scrollLeft += column.getBoundingClientRect().left -
      table.parentElement.getBoundingClientRect().left;
  });
  await page.waitForTimeout(2700);
  await page.screencast.showChapter('Speech case: honest abstention, no forced model analysis');
  await revealVerdict(spoken);
  await page.waitForTimeout(2500);
  await page.waitForFunction(() => window.__recordedInternalRun?.done, undefined, { timeout: 15000 });
  result = await page.evaluate(async () => {
    const status = window.__recordedInternalRun;
    if (status.error || status.ok === false) throw new Error(status.error || 'Notebook execution failed');
    const panel = window.jupyterapp.shell.currentWidget;
    await panel.context.save();
    const capture = panel.content.widgets[242].model.outputs.toJSON()
      .find(output => output.data?.['application/json'])?.data['application/json'];
    if (!capture) throw new Error('No actual report output was emitted by the live cell.');
    const report = capture.report;
    if (!report['8_stance_predictions'].length || !report['9_nli_outputs'].length) {
      throw new Error('The internal case did not produce the expected real model outputs.');
    }
    return {
      outcome: report['10_supervisor_summary'].outcome,
      verdict: report['11_limitations_and_abstention'].factual_verdict,
      stanceOutputs: report['8_stance_predictions'].length,
      nliOutputs: report['9_nli_outputs'].length,
      reportRunId: report.run_id
    };
  });
  await page.screencast.showChapter('LIVE rerun complete: real stance and NLI outputs');
  await reveal(tableWith(internal, 'entailment'));
  await page.waitForTimeout(2400);
  await tableWith(internal, 'entailment').evaluate(table => {
    const column = [...table.querySelectorAll('th')].find(th => th.textContent === 'NLI status');
    table.parentElement.scrollLeft += column.getBoundingClientRect().left -
      table.parentElement.getBoundingClientRect().left;
  });
  await page.waitForTimeout(2800);
  await page.screencast.showChapter('Actual Verdict Layer result — never a hardcoded verdict');
  await revealVerdict(internal);
  await page.waitForTimeout(3000);
} finally {
  await page.screencast.stop();
}
return result;
