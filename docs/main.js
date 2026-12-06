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

  function initResults() {
    var data = window.weightlessResults;
    if (!data) return;

    function isPending(value) {
      return value === null || value === undefined;
    }

    function rate(value) {
      return isPending(value) ? 'pending' : (value * 100).toFixed(1) + '%';
    }

    function duration(value) {
      return isPending(value) ? 'pending' : Number(value).toFixed(2) + ' ms';
    }

    function speed(value) {
      return isPending(value) ? 'pending' : Number(value).toFixed(1) + ' tok/s';
    }

    function status(value) {
      if (isPending(value)) return 'pending';
      return value ? 'PASS' : 'FAIL';
    }

    function tierStatus(tier) {
      if (tier.measured === false && !isPending(tier.verifier_pass_rate)) {
        return 'mock';
      }
      return status(tier.passed);
    }

    function row(cells) {
      var tr = document.createElement('tr');
      cells.forEach(function (value) {
        var td = document.createElement('td');
        td.textContent = value;
        tr.appendChild(td);
      });
      return tr;
    }

    var statusText = document.querySelector('[data-results-status]');
    if (statusText) {
      statusText.textContent =
        data.note + (data.status === 'sample' ? ' Showing sample placeholders.' : '');
    }

    var candidateBody = document.querySelector('[data-candidate-table] tbody');
    if (candidateBody) {
      candidateBody.textContent = '';
      var candidates = data.candidates || [];
      if (!candidates.length) {
        var empty = document.createElement('tr');
        var cell = document.createElement('td');
        cell.colSpan = 9;
        cell.textContent = 'No candidate results recorded.';
        empty.appendChild(cell);
        candidateBody.appendChild(empty);
      }
      candidates.forEach(function (candidate) {
        candidateBody.appendChild(
          row([
            candidate.name || 'unnamed',
            (candidate.role || 'candidate') +
              (candidate.measured === false &&
              !isPending(candidate.verifier_pass_rate)
                ? ' (mock)'
                : ''),
            rate(candidate.format_valid_rate),
            rate(candidate.safety_compliance_rate),
            rate(candidate.verifier_pass_rate),
            rate(candidate.exact_match_rate),
            duration(candidate.p95_latency_ms),
            speed(candidate.tokens_per_second),
            candidate.artifact_human || 'pending',
          ])
        );
      });
    }

    function budgetText(budgets) {
      if (!budgets) return 'pending';
      var parts = [];
      if (!isPending(budgets.ram_gb)) parts.push(budgets.ram_gb + ' GB RAM');
      if (!isPending(budgets.max_p95_latency_ms)) {
        parts.push('p95 <= ' + budgets.max_p95_latency_ms + ' ms');
      }
      if (!isPending(budgets.min_task_accuracy)) {
        parts.push('acc >= ' + budgets.min_task_accuracy);
      }
      return parts.length ? parts.join(', ') : 'pending';
    }

    var tierBody = document.querySelector('[data-tier-table] tbody');
    var tiers = data.tiers || [];
    if (tierBody) {
      tierBody.textContent = '';
      if (!tiers.length) {
        var emptyTier = document.createElement('tr');
        var tierCell = document.createElement('td');
        tierCell.colSpan = 6;
        tierCell.textContent = 'No tier results recorded.';
        emptyTier.appendChild(tierCell);
        tierBody.appendChild(emptyTier);
      }
      tiers.forEach(function (tier) {
        tierBody.appendChild(
          row([
            tier.tier || 'unknown',
            budgetText(tier.budgets),
            duration(tier.p95_latency_ms),
            rate(tier.verifier_pass_rate),
            speed(tier.tokens_per_second),
            tierStatus(tier),
          ])
        );
      });
    }

    var chart = document.querySelector('[data-tier-chart]');
    if (chart) {
      chart.textContent = '';
      if (!tiers.length) {
        var chartNote = document.createElement('p');
        chartNote.className = 'tier-note';
        chartNote.textContent = 'Pending: no measured run exists for any tier.';
        chart.appendChild(chartNote);
      }
      tiers.forEach(function (tier) {
        var barRow = document.createElement('div');
        barRow.className = 'bar-row';

        var label = document.createElement('span');
        label.className = 'bar-label';
        label.textContent = tier.tier || 'unknown';

        var track = document.createElement('span');
        track.className = 'bar-track';
        var fill = document.createElement('span');
        fill.className = 'bar-fill';
        if (isPending(tier.verifier_pass_rate)) {
          fill.className += ' pending';
          fill.style.width = '100%';
        } else {
          if (tier.measured === false) fill.className += ' mock';
          fill.style.width =
            Math.max(2, Math.min(100, tier.verifier_pass_rate * 100)) + '%';
        }
        track.appendChild(fill);

        var gate = tier.budgets && tier.budgets.min_task_accuracy;
        if (!isPending(gate)) {
          var marker = document.createElement('span');
          marker.className = 'bar-gate';
          marker.style.left = Math.min(1, Math.max(0, gate)) * 100 + '%';
          track.appendChild(marker);
        }

        var value = document.createElement('span');
        value.className = 'bar-value';
        value.textContent = rate(tier.verifier_pass_rate);

        barRow.appendChild(label);
        barRow.appendChild(track);
        barRow.appendChild(value);
        chart.appendChild(barRow);
      });
    }
  }

  initResults();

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
