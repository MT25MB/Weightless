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

    function tierResult(name) {
      var results = window.weightlessResults;
      if (!results || !results.tiers) return null;
      for (var index = 0; index < results.tiers.length; index += 1) {
        if (results.tiers[index].tier === name) return results.tiers[index];
      }
      return null;
    }

    function taskTierResult(task, tierName) {
      var results = window.weightlessResults;
      if (!results || !results.tier_task_runs) return null;
      for (var index = 0; index < results.tier_task_runs.length; index += 1) {
        var run = results.tier_task_runs[index];
        if (run.task === task && run.tier === tierName &&
            run.measured === true && run.mock === false) {
          return run;
        }
      }
      return null;
    }

    function hasMeasurement(result) {
      return !!result &&
        result.measured !== false &&
        result.verifier_pass_rate !== null &&
        result.verifier_pass_rate !== undefined;
    }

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
      var taskRun = taskTierResult(state.task, state.tier);
      var result = taskRun || tierResult(state.tier);
      // Prefer measured per-task tier runs from tier_task_runs; fall back to
      // legacy tier-level rows only when their task_type matches the selection.
      var taskMatches = !!taskRun || (!!result && result.task_type === state.task);
      if (hasMeasurement(result) && taskMatches) {
        var latency =
          result.p95_latency_ms === null || result.p95_latency_ms === undefined
            ? 'n/a'
            : Number(result.p95_latency_ms).toFixed(2) + ' ms';
        if (state.metric === 'memory') {
          var rss = result.peak_rss_bytes === null || result.peak_rss_bytes === undefined
            ? 'n/a'
            : (Number(result.peak_rss_bytes) / 1048576).toFixed(1) + ' MiB';
          measured.textContent = 'peak RSS ' + rss + ' (limit ' +
            tier.getAttribute('data-ram') + ' GB RAM)';
        } else if (state.metric === 'tokens') {
          var tps = result.tokens_per_second === null || result.tokens_per_second === undefined
            ? 'n/a'
            : Number(result.tokens_per_second).toFixed(1);
          measured.textContent = tps + ' tok/s, p95 ' + latency;
        } else {
          measured.textContent =
            'verifier ' + (result.verifier_pass_rate * 100).toFixed(1) + '%, p95 ' + latency;
        }
        note.textContent = 'Measured values come from the synced benchmark report.';
      } else if (result && result.measured === false && result.verifier_pass_rate != null && taskMatches) {
        measured.textContent = 'mock only (not a measurement)';
        note.textContent = 'Budgets come from configs/targets.yaml. This run is not a measurement.';
      } else {
        var blocked = window.weightlessResults &&
          window.weightlessResults.blocked_tiers &&
          window.weightlessResults.blocked_tiers[state.tier];
        measured.textContent = blocked ? 'pending (' + blocked + ')' : 'pending';
        note.textContent = blocked
          ? 'Budgets come from configs/targets.yaml. No measured run exists for this blocked tier.'
          : 'Budgets come from configs/targets.yaml. No measured run exists for this selection yet.';
      }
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
      var reports = (data.ingestion || []).length;
      var kinds = [];
      (data.ingestion || []).forEach(function (item) {
        if (kinds.indexOf(item.kind) === -1) kinds.push(item.kind);
      });
      statusText.textContent =
        data.note +
        (data.status === 'sample' ? ' Showing sample placeholders.' : '') +
        (reports
          ? ' ' + reports + ' report(s) ingested' +
            (kinds.length ? ' (' + kinds.join(', ') + ')' : '') + '.'
          : '');
    }

    function ggufText(candidate) {
      if (!candidate.gguf_files || !candidate.gguf_files.length) return 'n/a';
      return candidate.gguf_files
        .map(function (item) {
          return (item.quant || 'unknown') + ' ' + (item.human || '');
        })
        .join(', ');
    }

    var candidateBody = document.querySelector('[data-candidate-table] tbody');
    if (candidateBody) {
      candidateBody.textContent = '';
      var candidates = data.candidates || [];
      if (!candidates.length) {
        var empty = document.createElement('tr');
        var cell = document.createElement('td');
        cell.colSpan = 12;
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
            ggufText(candidate),
            candidate.peak_rss_human || 'n/a',
            candidate.vram_human || 'n/a',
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
        tierCell.colSpan = 9;
        tierCell.textContent = 'No tier results recorded.';
        emptyTier.appendChild(tierCell);
        tierBody.appendChild(emptyTier);
      }
      tiers.forEach(function (tier) {
        tierBody.appendChild(
          row([
            tier.tier || 'unknown',
            budgetText(tier.budgets),
            tier.artifact_human || 'n/a',
            duration(tier.p95_latency_ms),
            rate(tier.verifier_pass_rate),
            speed(tier.tokens_per_second),
            tierStatus(tier),
            tier.peak_rss_human || 'n/a',
            tier.vram_human || 'n/a',
          ])
        );
      });
    }

    var machine = document.querySelector('[data-machine]');
    if (machine) {
      if (data.system) {
        var parts = [];
        if (data.system.cpu_logical_cores !== null && data.system.cpu_logical_cores !== undefined) {
          parts.push(data.system.cpu_logical_cores + ' logical cores');
        }
        if (data.system.available_ram_human) parts.push(data.system.available_ram_human + ' RAM');
        if (data.system.gpu_vram_human) parts.push(data.system.gpu_vram_human + ' VRAM');
        if (data.system.runtime_backend) parts.push('backend ' + data.system.runtime_backend);
        machine.textContent = parts.length ? 'Machine: ' + parts.join(', ') + '.' : '';
      } else {
        machine.textContent = '';
      }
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

  function initTaskExplorer(root) {
    var examples = window.weightlessTaskExamples;
    if (!examples || !examples.tasks) return;
    var taskButtons = Array.prototype.slice.call(root.querySelectorAll('[data-example-task]'));
    var tierButtons = Array.prototype.slice.call(root.querySelectorAll('[data-example-tier]'));
    if (!taskButtons.length) return;
    var title = root.querySelector('[data-example-title]');
    var budget = root.querySelector('[data-example-budget]');
    var measured = root.querySelector('[data-example-measured]');
    var cases = root.querySelector('[data-example-cases]');
    var note = root.querySelector('[data-example-note]');
    var state = {
      task: taskButtons[0].getAttribute('data-example-task'),
      tier: tierButtons.length ? tierButtons[0].getAttribute('data-example-tier') : '',
    };

    function tierData(name) {
      var results = window.weightlessResults;
      if (!results || !results.tiers) return null;
      for (var index = 0; index < results.tiers.length; index += 1) {
        if (results.tiers[index].tier === name) return results.tiers[index];
      }
      return null;
    }

    function sortKeys(value) {
      if (Array.isArray(value)) return value.map(sortKeys);
      if (value && typeof value === 'object') {
        var sorted = {};
        Object.keys(value).sort().forEach(function (key) {
          sorted[key] = sortKeys(value[key]);
        });
        return sorted;
      }
      return value;
    }

    function normalized(task, value) {
      var text = value === null || value === undefined ? '' : String(value).trim();
      if (task === 'json_formatter') {
        try {
          return JSON.stringify(sortKeys(JSON.parse(text)));
        } catch (error) {
          return text;
        }
      }
      return text.replace(/\s+/g, ' ');
    }

    function tierLabel(name) {
      var button = tierButtons.filter(function (item) {
        return item.getAttribute('data-example-tier') === name;
      })[0];
      return button ? button.textContent : name;
    }

    function outputRow(label, value, kind, task, expected) {
      var wrapper = document.createElement('div');
      wrapper.className = 'example-row ' + kind;
      var dt = document.createElement('dt');
      dt.textContent = label;
      var dd = document.createElement('dd');
      var code = document.createElement('code');
      code.textContent = value;
      dd.appendChild(code);
      if (kind !== 'expected') {
        var verdict = document.createElement('span');
        var matches = normalized(task, value) === normalized(task, expected);
        verdict.className = 'example-verdict ' + (matches ? 'match' : 'miss');
        verdict.textContent = matches ? 'matches expected' : 'differs from expected';
        dd.appendChild(verdict);
      }
      wrapper.appendChild(dt);
      wrapper.appendChild(dd);
      return wrapper;
    }

    function caseCard(task, item) {
      var card = document.createElement('article');
      card.className = 'example-card';

      var prompt = document.createElement('p');
      prompt.className = 'example-prompt';
      var promptLabel = document.createElement('span');
      promptLabel.className = 'example-label';
      promptLabel.textContent = 'Prompt';
      prompt.appendChild(promptLabel);
      prompt.appendChild(document.createTextNode(item.prompt));
      card.appendChild(prompt);

      var outputs = document.createElement('dl');
      outputs.className = 'example-outputs';
      outputs.appendChild(outputRow('Expected', item.expected, 'expected', task, item.expected));
      outputs.appendChild(outputRow('Distilled', item.distilled, 'distilled', task, item.expected));
      outputs.appendChild(outputRow('Baseline', item.baseline, 'baseline', task, item.expected));
      card.appendChild(outputs);

      if (item.note) {
        var caseNote = document.createElement('p');
        caseNote.className = 'example-note';
        caseNote.textContent = item.note;
        card.appendChild(caseNote);
      }
      return card;
    }

    function renderTier() {
      var tier = tierData(state.tier);
      if (!tier) {
        if (budget) budget.textContent = 'configured budget unavailable';
        if (measured) measured.textContent = 'pending';
        return;
      }
      var limits = tier.budgets || {};
      var parts = [];
      if (limits.ram_gb !== undefined && limits.ram_gb !== null) {
        parts.push(limits.ram_gb + ' GB RAM');
      }
      if (limits.vram_gb !== undefined && limits.vram_gb !== null) {
        parts.push(limits.vram_gb + ' GB VRAM');
      }
      if (limits.storage_gb !== undefined && limits.storage_gb !== null) {
        parts.push(limits.storage_gb + ' GB storage');
      }
      if (limits.max_p95_latency_ms !== undefined) {
        parts.push('p95 <= ' + limits.max_p95_latency_ms + ' ms');
      }
      if (limits.min_task_accuracy !== undefined) {
        parts.push('accuracy >= ' + limits.min_task_accuracy);
      }
      if (budget) budget.textContent = parts.join(', ') || 'not configured';

      if (!measured) return;
      if (tier.verifier_pass_rate === null || tier.verifier_pass_rate === undefined) {
        measured.textContent = 'pending: no measured run';
      } else if (tier.measured === false) {
        measured.textContent = 'mock only (not a measurement)';
      } else {
        var latency =
          tier.p95_latency_ms === null || tier.p95_latency_ms === undefined
            ? 'n/a'
            : Number(tier.p95_latency_ms).toFixed(2) + ' ms';
        measured.textContent =
          'verifier ' + (tier.verifier_pass_rate * 100).toFixed(1) + '%, p95 ' + latency;
      }
    }

    function render() {
      var task = examples.tasks[state.task];
      if (!task) return;
      if (title) title.textContent = task.label + ' on ' + tierLabel(state.tier);
      if (cases) {
        cases.textContent = '';
        task.cases.forEach(function (item) {
          cases.appendChild(caseCard(state.task, item));
        });
      }
      if (note) note.textContent = task.note || examples.note || '';
      renderTier();
    }

    taskButtons.forEach(function (button) {
      button.addEventListener('click', function () {
        state.task = button.getAttribute('data-example-task');
        pressOnly(taskButtons, button);
        render();
      });
    });
    tierButtons.forEach(function (button) {
      button.addEventListener('click', function () {
        state.tier = button.getAttribute('data-example-tier');
        pressOnly(tierButtons, button);
        render();
      });
    });
    render();
  }

  function initComplianceChart() {
    var data = window.weightlessResults;
    var figure = document.querySelector('[data-compliance-figure]');
    if (!data || !figure || !data.candidates) return;
    var byName = {};
    data.candidates.forEach(function (candidate) {
      byName[candidate.name] = candidate;
    });
    var baseline = byName['baseline-qwen2.5-0.5b-instruct'];
    var measured = byName['weightless-v0_5-sft-q4_k_m-gbnf'] || byName['qwen2.5:7b-gbnf'];
    if (!baseline || !measured || !measured.measured) return;

    var sources = { baseline: baseline, distilled: measured };
    var bars = figure.querySelectorAll('[data-compliance-bar]');
    var rendered = 0;
    Array.prototype.slice.call(bars).forEach(function (bar) {
      var key = bar.getAttribute('data-compliance-bar');
      var parts = key ? key.split(':') : [];
      var source = sources[parts[0]];
      var field = parts[2];
      var task = parts[1];
      if (!source) return;
      var rate = null;
      if (field === 'exact_match_rate' && source.task_breakdown) {
        var breakdown = source.task_breakdown[task + '_v1'] || source.task_breakdown[task];
        if (breakdown && typeof breakdown === 'string') {
          var m = breakdown.match(/(\d+)\s*\/\s*(\d+)/);
          if (m) rate = Number(m[1]) / Number(m[2]);
        }
      }
      if (rate === null) {
        if (source[field] === null || source[field] === undefined) return;
        rate = Number(source[field]);
      }
      if (!isFinite(rate) || rate < 0 || rate > 1) return;
      bar.setAttribute('width', String(Math.round(rate * 90)));
      bar.setAttribute('class', parts[0] === 'distilled'
        ? 'bar-measured-accent' : 'bar-measured');
      var label = figure.querySelector('[data-compliance-value="' + key + '"]');
      if (label) label.textContent = (rate * 100).toFixed(1) + '%';
      rendered += 1;
    });

    if (!rendered) return;
    var caption = figure.querySelector('[data-compliance-caption]');
    if (caption) {
      var breakdown = measured.task_breakdown || {};
      var detail = Object.keys(breakdown).map(function (task) {
        return task + ' ' + breakdown[task];
      }).join(', ');
      caption.textContent =
        'Measured: baseline-qwen2.5-0.5b-instruct vs ' + measured.name + ' ' +
        'from the synced reports (format validity, safety compliance, exact match). ' +
        'Per-task verifier pass rate: ' + detail + '.';
    }
    var title = document.getElementById('chart-tasks-title');
    if (title) {
      title.textContent =
        'Measured chart comparing baseline-qwen2.5-0.5b-instruct with ' +
        measured.name + ' on format validity, safety compliance and exact match.';
    }
  }

  document.querySelectorAll('[data-task-explorer]').forEach(initTaskExplorer);
  initResults();
  initComplianceChart();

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
