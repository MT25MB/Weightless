/* Progressive enhancement only: every panel is visible without JavaScript. */
(function () {
  'use strict';

  function initTabs(root) {
    var tablist = root.querySelector('[role="tablist"]');
    if (!tablist) return;

    var tabs = Array.prototype.slice.call(tablist.querySelectorAll('[role="tab"]'));
    var panels = tabs.map(function (tab) {
      return document.getElementById(tab.getAttribute('aria-controls'));
    });
    if (!tabs.length || panels.some(function (panel) { return !panel; })) return;

    function activate(index, moveFocus) {
      tabs.forEach(function (tab, i) {
        var selected = i === index;
        tab.setAttribute('aria-selected', String(selected));
        tab.tabIndex = selected ? 0 : -1;
        panels[i].hidden = !selected;
      });
      if (moveFocus) tabs[index].focus();
    }

    tabs.forEach(function (tab, i) {
      tab.addEventListener('click', function () {
        activate(i, false);
      });
      tab.addEventListener('keydown', function (event) {
        var target = null;
        if (event.key === 'ArrowRight') target = (i + 1) % tabs.length;
        else if (event.key === 'ArrowLeft') target = (i - 1 + tabs.length) % tabs.length;
        else if (event.key === 'Home') target = 0;
        else if (event.key === 'End') target = tabs.length - 1;
        if (target !== null) {
          event.preventDefault();
          activate(target, true);
        }
      });
    });

    var initial = tabs.findIndex(function (tab) {
      return tab.getAttribute('aria-selected') === 'true';
    });
    activate(initial >= 0 ? initial : 0, false);
  }

  document.querySelectorAll('[data-tabs]').forEach(initTabs);

  function pressOnly(buttons, selected) {
    buttons.forEach(function (button) {
      button.setAttribute('aria-pressed', String(button === selected));
    });
  }

  function initBenchmarkExplorer(root) {
    var tiers = Array.prototype.slice.call(root.querySelectorAll('[data-tier]'));
    if (!tiers.length) return;
    var tasks = Array.prototype.slice.call(root.querySelectorAll('[data-task]'));
    var metrics = Array.prototype.slice.call(root.querySelectorAll('[data-metric]'));
    var state = {
      task: tasks.length ? tasks[0].getAttribute('data-task') : 'cli_helper',
      tier: tiers[0].getAttribute('data-tier'),
      metric: metrics.length ? metrics[0].getAttribute('data-metric') : 'accuracy',
    };
    var title = root.querySelector('[data-explorer-title]');
    var budget = root.querySelector('[data-budget]');
    var measured = root.querySelector('[data-measured]');
    var note = root.querySelector('[data-explorer-note]');
    var metricLabels = {
      accuracy: 'accuracy gate',
      memory: 'memory budget',
      tokens: 'tokens/sec gate',
    };

    function render() {
      var tier = root.querySelector('[data-tier="' + state.tier + '"]');
      var taskLabels = {
        cli_helper: 'cli_helper (shell verifier)',
        json_formatter: 'json_formatter (JSON schema verifier)',
        regex_builder: 'regex_builder (regex verifier)',
      };
      var task = taskLabels[state.task] || taskLabels.cli_helper;
      title.textContent =
        task + ' on ' + tier.getAttribute('data-label') + ': ' + metricLabels[state.metric];
      if (state.metric === 'memory') {
        budget.textContent =
          tier.getAttribute('data-ram') + ' GB RAM, ' +
          tier.getAttribute('data-vram') + ' GB VRAM, ' +
          tier.getAttribute('data-storage') + ' GB storage';
      } else if (state.metric === 'tokens') {
        budget.textContent =
          'p95 ' + tier.getAttribute('data-p95') + ' ms; at most ' +
          tier.getAttribute('data-drop') + '% tokens/sec drop';
      } else {
        budget.textContent = tier.getAttribute('data-accuracy') + ' minimum task accuracy';
      }
      measured.textContent = 'pending';
      note.textContent =
        'Budgets come from configs/targets.yaml. No measured run exists for this selection yet.';
    }

    function bind(buttons, key) {
      buttons.forEach(function (button) {
        button.addEventListener('click', function () {
          state[key] = button.getAttribute('data-' + key);
          pressOnly(buttons, button);
          render();
        });
      });
    }

    bind(tasks, 'task');
    bind(tiers, 'tier');
    bind(metrics, 'metric');
    render();
  }

  function initStudentPicker(root) {
    var buttons = Array.prototype.slice.call(root.querySelectorAll('[data-model]'));
    if (!buttons.length) return;
    var fields = {
      id: root.querySelector('[data-student-id]'),
      params: root.querySelector('[data-student-params]'),
      family: root.querySelector('[data-student-family]'),
      seq: root.querySelector('[data-student-seq]'),
      note: root.querySelector('[data-student-note]'),
    };

    function render(button) {
      fields.id.textContent = button.getAttribute('data-model');
      fields.params.textContent = button.getAttribute('data-params') + 'B';
      fields.family.textContent = button.getAttribute('data-family');
      fields.seq.textContent = button.getAttribute('data-seq');
      fields.note.textContent = button.getAttribute('data-note');
    }

    buttons.forEach(function (button) {
      button.addEventListener('click', function () {
        pressOnly(buttons, button);
        render(button);
      });
    });
    render(buttons[0]);
  }

  document.querySelectorAll('[data-explorer]').forEach(initBenchmarkExplorer);
  document.querySelectorAll('[data-student-picker]').forEach(initStudentPicker);

  document.querySelectorAll('.code-block').forEach(function (block) {
    var code = block.querySelector('code');
    if (!code || !navigator.clipboard) return;
    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'copy-button';
    button.textContent = 'Copy';
    button.addEventListener('click', function () {
      navigator.clipboard
        .writeText(code.textContent.trim())
        .then(function () {
          button.textContent = 'Copied';
          window.setTimeout(function () {
            button.textContent = 'Copy';
          }, 1500);
        })
        .catch(function () {
          button.textContent = 'Copy failed';
        });
    });
    block.appendChild(button);
  });
})();
