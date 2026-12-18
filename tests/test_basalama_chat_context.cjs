
'use strict';
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const assert = require('node:assert/strict');
const {test} = require('node:test');
const vm = require('node:vm');

const source = readFileSync(join(__dirname, '../app/chat/illama_chat.py'), 'utf8');
function block(start, end) {
  const a = source.indexOf(start);
  const b = source.indexOf(end, a);
  assert.ok(a >= 0 && b > a, start);
  return source.slice(a, b);
}
const code = [
  block('const MAX_CONTEXT = 1048576;', 'function formatTokensShort('),
  block('function normalizeContextInputs()', 'function currentSettings()'),
  block('function currentSettings()', 'function normalizeMessage('),
];
// Use the real settings, creation and submission code against mocked JSON endpoints.
code.push(
  block('async function createChatOnServer()', 'async function newChat()'),
  block('async function generateAssistantFromCurrentHistory(', "window.addEventListener('pagehide'"),
);

function browser(model, presetLimit) {
  const requests = [];
  const page = {
    modelSelect: {value: model},
    inputCtxInput: {value: '8192'},
    numPredictInput: {value: '2048'},
    thinkingPreference: 'default',
    thinkingModel: model,
    thinkingReady: Promise.resolve(),
    keepScrollToggle: {checked: true},
    webSearchToggle: {checked: false},
    mathToolsToggle: {checked: true},
    systemPromptInput: {value: 'local test'},
    settingsDetails: {open: false},
    document: {querySelectorAll: () => []},
    getSamplingSettings: () => ({}),
    applySamplingSettings() {}, updateSettingsSummary() {}, loadThinking() {},
    savedThinking: () => 'default',
    AbortController, crypto: {randomUUID: () => 'synthetic-request'},
    setStatus() {},
    setSending(active) {page.isSending = active;},
    chatRequestHeaders: () => ({'Content-Type': 'application/json'}),
    validateThinkingInput: () => true,
    thinkingSelection: () => 'default',
    compactMessagesForOllama: () => [{role:'user', content:'hello'}],
    window: {savedDecodeLimit: () => 0},
    addError(reason) {assert.fail(reason);},
    generationDelay() {assert.fail('a valid request should not retry');},
    watchChatGeneration() {},
    isSending: false,
    currentChatId: null,
    currentController: null,
    currentGenerationId: null,
    currentGenerationRequestId: null,
    async fetch(path, option) {
      assert.equal(option.method, 'POST');
      const body = JSON.parse(option.body);
      requests.push({path, body});
      if (path === '/chats') {
        return {ok: true, json: async () => ({chat: {id:'synthetic-chat', ...body}})};
      }
      assert.equal(path, '/chat');
      return {ok: true, json: async () => ({generation:{id:'synthetic-generation'}})};
    },
  };
  vm.createContext(page);
  vm.runInContext(code.join('\n'), page);
  if (presetLimit) {
    vm.runInContext('presetContextLimits.set(modelSelect.value, ' + presetLimit + ')', page);
  }
  return {page, requests};
}

test('new saved-preset chat preserves the selected budget through both POST requests', async () => {
  const route = 'saved-preset/synthetic-two-stage';
  const {page, requests} = browser(route, 16384);
  const chat = await page.createChatOnServer();
  assert.equal(requests[0].path, '/chats');
  assert.equal(requests[0].body.model, route);
  assert.equal(chat.settings.context_limit, 8192);
  assert.equal(chat.settings.num_ctx, 8192);
  assert.equal(chat.settings.input_ctx, 6144);
  assert.equal(chat.settings.output_ctx, 2048);
  assert.equal(chat.settings.num_predict, 2048);

  // New-chat UI opens the saved session and reapplies its settings before Send.
  page.currentChatId = chat.id;
  page.inputCtxInput.value = '16384';
  page.applySettings(chat.settings);
  await page.generateAssistantFromCurrentHistory();
  assert.equal(requests[1].path, '/chat');
  const body = requests[1].body;
  assert.equal(body.model, route);
  assert.equal(body.chat_id, chat.id);
  assert.equal(body.num_ctx, 8192);
  assert.equal(body.input_ctx, 6144);
  assert.equal(body.num_predict, 2048);
  assert.equal(body.math_tools, false);
});

test('standalone new-chat default and selected output cap are unchanged', async () => {
  const {page, requests} = browser('illama/synthetic-standalone');
  await page.createChatOnServer();
  const {model, settings} = requests[0].body;
  assert.equal(model, 'illama/synthetic-standalone');
  assert.equal(settings.context_limit, 262144);
  assert.equal(settings.num_ctx, 262144);
  assert.equal(settings.output_ctx, 2048);
  assert.equal(settings.input_ctx, 262144 - 2048);
});

