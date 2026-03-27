from __future__ import annotations

from io import BytesIO
from typing import Dict, List, Tuple

import pandas as pd
from flask import Flask, render_template_string, request


app = Flask(__name__)


LEVELS = ["Low", "Medium", "High"]

LABEL_MAP = {
		"low": "Low",
		"l": "Low",
		"mild": "Low",
		"minimal": "Low",
		"0": "Low",
		"1": "Low",
		"medium": "Medium",
		"med": "Medium",
		"moderate": "Medium",
		"mid": "Medium",
		"2": "Medium",
		"high": "High",
		"h": "High",
		"severe": "High",
		"elevated": "High",
		"3": "High",
}

WELLNESS = {
		"Low": [
				"Keep a consistent sleep-wake schedule to protect your current balance.",
				"Use a 5-minute evening reflection to notice small stress triggers early.",
				"Stay hydrated and take short sunlight breaks to keep energy stable.",
		],
		"Medium": [
				"Use the 4-7-8 breathing pattern for 3 rounds when tension rises.",
				"Time-block your day into focus sprints plus short recovery breaks.",
				"Limit late-evening screen time to reduce cognitive overload before bed.",
		],
		"High": [
				"Prioritize recovery first: simplify commitments for the next 48 hours.",
				"Try a 10-minute guided body scan to lower physiological arousal.",
				"Reach out to a trusted person or professional for active support.",
		],
}

EXERCISES = {
		"Low": [
				{"name": "Brisk Walk", "duration": "20 min", "benefit": "Improves mood and focus"},
				{"name": "Mobility Flow", "duration": "12 min", "benefit": "Prevents stiffness from desk work"},
				{"name": "Box Breathing", "duration": "5 min", "benefit": "Maintains calm baseline"},
		],
		"Medium": [
				{"name": "Yoga Stretch Session", "duration": "20 min", "benefit": "Releases muscular tension"},
				{"name": "Interval Walk", "duration": "18 min", "benefit": "Burns stress hormones efficiently"},
				{"name": "Progressive Muscle Relaxation", "duration": "10 min", "benefit": "Reduces body-level anxiety"},
		],
		"High": [
				{"name": "Grounding Walk", "duration": "15 min", "benefit": "Stabilizes breathing and heart rate"},
				{"name": "Gentle Yin Yoga", "duration": "25 min", "benefit": "Activates relaxation response"},
				{"name": "Extended Exhale Breathing", "duration": "8 min", "benefit": "Downshifts nervous system"},
		],
}


def normalize_label(value: object) -> str:
		if pd.isna(value):
				return "Medium"
		key = str(value).strip().lower()
		return LABEL_MAP.get(key, "Medium")


def find_stress_label_column(df: pd.DataFrame) -> str | None:
		for col in df.columns:
				c = str(col).strip().lower()
				if c in {"stress", "stress_level", "stresslevel", "stress label", "label"}:
						return col
				if "stress" in c and ("level" in c or "label" in c):
						return col
		return None


def find_stress_numeric_column(df: pd.DataFrame) -> str | None:
		for col in df.columns:
				c = str(col).strip().lower()
				if "stress" in c and pd.api.types.is_numeric_dtype(df[col]):
						return col
		return None


def derive_stress_levels(df: pd.DataFrame, numeric_col: str | None) -> pd.Series:
		if not numeric_col:
				return pd.Series(["Medium"] * len(df), index=df.index)

		values = pd.to_numeric(df[numeric_col], errors="coerce")
		if values.isna().all():
				return pd.Series(["Medium"] * len(df), index=df.index)

		lo = values.quantile(0.33)
		hi = values.quantile(0.66)

		def bucket(v: float) -> str:
				if pd.isna(v):
						return "Medium"
				if v <= lo:
						return "Low"
				if v <= hi:
						return "Medium"
				return "High"

		return values.apply(bucket)


def build_stress_levels(df: pd.DataFrame) -> pd.Series:
		work = df.copy()
		work.columns = [str(c).strip() for c in work.columns]

		label_col = find_stress_label_column(work)
		if label_col:
				return work[label_col].apply(normalize_label)

		numeric_col = find_stress_numeric_column(work)
		return derive_stress_levels(work, numeric_col)


def stress_distribution_and_prediction(df: pd.DataFrame) -> Tuple[List[int], str]:
		if len(df) == 0:
				return [0, 0, 0], "Medium"

		levels = build_stress_levels(df)
		distribution = levels.value_counts().reindex(LEVELS, fill_value=0)
		predicted = str(distribution.idxmax()) if distribution.sum() else "Medium"
		return distribution.tolist(), predicted


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int], str]:
		raw_count = len(df)

		df = df.copy()
		df.columns = [str(c).strip() for c in df.columns]

		# Remove completely empty rows and exact duplicates.
		before_empty_drop = len(df)
		df = df.dropna(how="all")
		empty_row_removed = max(before_empty_drop - len(df), 0)

		before_dedupe = len(df)
		df = df.drop_duplicates()
		duplicate_removed = max(before_dedupe - len(df), 0)

		missing_filled = int(df.isna().sum().sum())

		for col in df.columns:
				if pd.api.types.is_object_dtype(df[col]):
						df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

		for col in df.columns:
				if pd.api.types.is_numeric_dtype(df[col]):
						median = df[col].median()
						fill_value = 0 if pd.isna(median) else median
						df[col] = df[col].fillna(fill_value)
				else:
						mode = df[col].mode(dropna=True)
						fill_value = mode.iloc[0] if not mode.empty else "Unknown"
						df[col] = df[col].fillna(fill_value)

		df["Stress_Level"] = build_stress_levels(df)

		distribution = (
				df["Stress_Level"].value_counts().reindex(LEVELS, fill_value=0).to_dict()  # type: ignore[arg-type]
		)
		predicted_level = max(distribution, key=distribution.get) if len(df) else "Medium"

		metrics = {
				"raw_count": raw_count,
				"cleaned_count": len(df),
				"removed_count": max(raw_count - len(df), 0),
				"total_records": len(df),
				"empty_row_removed": empty_row_removed,
				"duplicate_removed": duplicate_removed,
				"missing_filled": missing_filled,
		}
		return df, metrics, predicted_level


def parse_upload(file_name: str, data: bytes) -> pd.DataFrame:
		name = file_name.lower()
		bio = BytesIO(data)
		if name.endswith(".csv"):
				return pd.read_csv(bio)
		if name.endswith(".xlsx") or name.endswith(".xls"):
				return pd.read_excel(bio)
		raise ValueError("Unsupported file format. Please upload CSV or Excel.")


PAGE = """
<!doctype html>
<html lang="en">
<head>
	<meta charset="utf-8" />
	<meta name="viewport" content="width=device-width, initial-scale=1" />
	<title>StressIQ</title>
	<link rel="preconnect" href="https://fonts.googleapis.com">
	<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
	<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@400;600;700;800&display=swap" rel="stylesheet">
	<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
	<style>
		:root {
			--bg: #f2efe9;
			--bg-soft: #e7e2d8;
			--panel: rgba(255, 253, 248, .84);
			--text: #1a1b20;
			--muted: #616572;
			--line: rgba(26, 27, 32, .13);
			--accent: #ff6e3a;
			--accent-2: #00a7a0;
			--accent-3: #f0ba00;
			--danger: #d53454;
			--shadow: 0 24px 44px rgba(33, 29, 21, .11);
		}

		[data-theme="dark"] {
			--bg: #0e1218;
			--bg-soft: #181f2b;
			--panel: rgba(28, 36, 48, .76);
			--text: #eff2f6;
			--muted: #9eabbd;
			--line: rgba(239, 242, 246, .14);
			--accent: #ff8d4f;
			--accent-2: #2bc3bb;
			--accent-3: #ffd55e;
			--danger: #ff6c8d;
			--shadow: 0 24px 48px rgba(0, 0, 0, .38);
		}

		* { box-sizing: border-box; }
		html, body { margin: 0; padding: 0; }
		body {
			font-family: "Syne", sans-serif;
			color: var(--text);
			min-height: 100vh;
			overflow-x: hidden;
			background:
				radial-gradient(circle at 5% 0%, rgba(255, 110, 58, .24), transparent 35%),
				radial-gradient(circle at 90% 10%, rgba(0, 167, 160, .22), transparent 35%),
				linear-gradient(120deg, var(--bg), var(--bg-soft));
			transition: background .4s ease, color .35s ease;
		}

		.noise {
			position: fixed;
			inset: 0;
			pointer-events: none;
			opacity: .06;
			background-image: radial-gradient(circle at 2px 2px, #000 1px, transparent 0);
			background-size: 24px 24px;
		}

		.shell {
			width: min(1280px, calc(100vw - 1.4rem));
			margin: 0 auto;
			padding: clamp(1rem, 2.8vw, 2rem) 0 2.2rem;
		}

		.card {
			background: var(--panel);
			border: 1px solid var(--line);
			border-radius: 18px;
			box-shadow: var(--shadow);
			backdrop-filter: blur(10px);
			overflow: hidden;
		}

		.hero {
			display: grid;
			grid-template-columns: 1.25fr .75fr;
			gap: 1rem;
			padding: 1.1rem;
			align-items: stretch;
			animation: slide-in .8s cubic-bezier(.2,.75,.2,1);
		}

		.hero-main {
			padding: 1.1rem;
			border-radius: 14px;
			background: linear-gradient(135deg, rgba(255, 110, 58, .11), rgba(0, 167, 160, .10));
			border: 1px solid var(--line);
		}

		.eyebrow {
			margin: 0;
			font-family: "DM Mono", monospace;
			font-size: .76rem;
			text-transform: uppercase;
			letter-spacing: .14em;
			color: var(--muted);
		}

		h1 {
			margin: .5rem 0 .35rem;
			font-size: clamp(2.1rem, 4vw, 3.4rem);
			line-height: .98;
			letter-spacing: -.015em;
		}

		.lead {
			margin: 0;
			max-width: 52ch;
			color: var(--muted);
			font-family: "DM Mono", monospace;
			font-size: .9rem;
		}

		.badges {
			display: flex;
			flex-wrap: wrap;
			gap: .5rem;
			margin-top: .85rem;
		}

		.badge {
			padding: .32rem .6rem;
			border-radius: 999px;
			border: 1px solid var(--line);
			font-family: "DM Mono", monospace;
			font-size: .73rem;
			color: var(--muted);
			background: rgba(255,255,255,.18);
		}

		.hero-side {
			display: flex;
			flex-direction: column;
			gap: .7rem;
		}

		.theme-toggle {
			width: 100%;
			padding: .8rem .95rem;
			border-radius: 12px;
			border: 1px solid var(--line);
			background: rgba(255,255,255,.14);
			color: var(--text);
			font-family: "DM Mono", monospace;
			cursor: pointer;
			transition: transform .2s ease, border-color .2s ease;
		}
		.theme-toggle:hover { transform: translateY(-2px); border-color: var(--accent); }

		.upload {
			display: grid;
			grid-template-columns: 1fr auto;
			gap: .65rem;
		}

		input[type="file"] {
			width: 100%;
			padding: .68rem;
			border-radius: 12px;
			border: 1px dashed var(--line);
			background: rgba(255,255,255,.16);
			font-family: "DM Mono", monospace;
			font-size: .78rem;
			color: var(--muted);
		}

		.btn {
			padding: .73rem .95rem;
			border: none;
			border-radius: 12px;
			cursor: pointer;
			font-family: "DM Mono", monospace;
			font-size: .78rem;
			color: #fff;
			background: linear-gradient(125deg, var(--accent), var(--accent-2));
			transition: transform .2s ease, filter .2s ease;
		}
		.btn:hover { transform: translateY(-2px); filter: saturate(112%); }

		.error {
			margin: .65rem 0 0;
			font-family: "DM Mono", monospace;
			font-size: .82rem;
			color: var(--danger);
		}

		.dashboard {
			margin-top: 1rem;
			display: grid;
			gap: 1rem;
		}

		.tabs {
			display: flex;
			gap: .6rem;
			flex-wrap: wrap;
		}

		.tab-btn {
			border: 1px solid var(--line);
			background: rgba(255,255,255,.14);
			color: var(--text);
			font-family: "DM Mono", monospace;
			font-size: .78rem;
			padding: .5rem .78rem;
			border-radius: 10px;
			cursor: pointer;
			transition: transform .2s ease, border-color .2s ease, background .2s ease;
		}

		.tab-btn:hover {
			transform: translateY(-1px);
			border-color: var(--accent);
		}

		.tab-btn.active {
			background: linear-gradient(125deg, rgba(255, 110, 58, .23), rgba(0, 167, 160, .22));
			border-color: var(--accent);
		}

		.tab-panel {
			display: none;
			gap: .9rem;
		}

		.tab-panel.active {
			display: grid;
		}

		.metrics {
			display: grid;
			grid-template-columns: repeat(4, minmax(150px, 1fr));
			gap: .8rem;
		}

		.metric {
			padding: .95rem;
			position: relative;
			overflow: hidden;
		}

		.metric::after {
			content: "";
			position: absolute;
			right: -24px;
			top: -24px;
			width: 80px;
			height: 80px;
			border-radius: 50%;
			background: linear-gradient(120deg, rgba(255,110,58,.19), rgba(0,167,160,.16));
		}

		.metric h3 {
			margin: 0;
			font-size: .74rem;
			font-family: "DM Mono", monospace;
			text-transform: uppercase;
			letter-spacing: .12em;
			color: var(--muted);
		}

		.metric strong {
			display: block;
			margin-top: .4rem;
			font-size: clamp(1.45rem, 3vw, 2.2rem);
		}

		.two-up {
			display: grid;
			grid-template-columns: 1.1fr .9fr;
			gap: .9rem;
		}

		.section-card {
			padding: 1rem;
		}

		.section-head {
			display: flex;
			justify-content: space-between;
			align-items: center;
			gap: .6rem;
			margin-bottom: .6rem;
			flex-wrap: wrap;
		}

		.section-title {
			margin: 0;
			font-size: 1rem;
		}

		.chart-select {
			border-radius: 10px;
			border: 1px solid var(--line);
			padding: .35rem .5rem;
			font-family: "DM Mono", monospace;
			font-size: .78rem;
			background: transparent;
			color: var(--text);
		}

		.chart-area {
			height: 280px;
		}

		.stress-pill {
			display: inline-flex;
			padding: .25rem .58rem;
			border-radius: 999px;
			font-family: "DM Mono", monospace;
			font-size: .74rem;
			border: 1px solid var(--line);
			background: linear-gradient(120deg, rgba(255,110,58,.22), rgba(0,167,160,.22));
		}

		.copy {
			margin: .45rem 0 .7rem;
			font-size: .86rem;
			font-family: "DM Mono", monospace;
			color: var(--muted);
		}

		.list {
			margin: 0;
			padding-left: 1rem;
		}

		.list li {
			margin-bottom: .45rem;
			line-height: 1.3;
		}

		.split {
			display: grid;
			grid-template-columns: .95fr 1.05fr;
			gap: .9rem;
		}

		.exercise-item {
			border: 1px solid var(--line);
			background: rgba(255,255,255,.08);
			border-radius: 12px;
			padding: .62rem;
			margin-bottom: .55rem;
			font-family: "DM Mono", monospace;
			font-size: .8rem;
		}

		.exercise-item b {
			font-family: "Syne", sans-serif;
			font-size: .95rem;
			color: var(--accent);
		}

		.table-wrap {
			overflow: auto;
			max-height: 360px;
			border-radius: 12px;
			border: 1px solid var(--line);
			max-width: 100%;
		}

		.table-grid {
			display: grid;
			grid-template-columns: 1fr 1fr;
			gap: .9rem;
		}

		.cleaning-facts {
			display: grid;
			grid-template-columns: repeat(3, minmax(160px, 1fr));
			gap: .8rem;
		}

		.fact {
			padding: .72rem;
			border-radius: 12px;
			border: 1px solid var(--line);
			background: rgba(255,255,255,.08);
		}

		.fact h4 {
			margin: 0;
			font-size: .72rem;
			font-family: "DM Mono", monospace;
			text-transform: uppercase;
			letter-spacing: .09em;
			color: var(--muted);
		}

		.fact strong {
			display: block;
			margin-top: .3rem;
			font-size: 1.4rem;
		}

		table {
			width: 100%;
			border-collapse: collapse;
			font-family: "DM Mono", monospace;
			font-size: .77rem;
		}

		th, td {
			padding: .52rem .5rem;
			text-align: left;
			border-bottom: 1px solid var(--line);
			white-space: nowrap;
		}

		th {
			position: sticky;
			top: 0;
			z-index: 1;
			background: rgba(0,0,0,.07);
		}

		.reveal {
			opacity: 0;
			transform: translateY(10px);
			transition: opacity .55s ease, transform .55s ease;
		}
		.reveal.show {
			opacity: 1;
			transform: translateY(0);
		}

		@keyframes slide-in {
			from { opacity: 0; transform: translateY(16px); }
			to { opacity: 1; transform: translateY(0); }
		}

		@media (max-width: 980px) {
			.hero { grid-template-columns: 1fr; }
			.metrics { grid-template-columns: repeat(2, minmax(140px, 1fr)); }
			.two-up, .split { grid-template-columns: 1fr; }
			.table-grid { grid-template-columns: 1fr; }
			.cleaning-facts { grid-template-columns: 1fr; }
			.upload { grid-template-columns: 1fr; }
		}

		@media (max-width: 620px) {
			.shell { width: calc(100vw - .9rem); }
			h1 { font-size: 2rem; }
			.metrics { grid-template-columns: 1fr; }
			.hero-main, .section-card { padding: .85rem; }
			.chart-area { height: 230px; }
		}
	</style>
</head>
<body data-theme="light">
	<div class="noise"></div>
	<main class="shell">
		<section class="card hero">
			<div class="hero-main">
				<p class="eyebrow">Mindful Analytics Studio</p>
				<h1>StressIQ</h1>
				<p class="lead">Drop in a stress dataset, auto-clean inconsistent values, and instantly see meaningful stress insights with personal recovery guidance.</p>
				<div class="badges">
					<span class="badge">CSV/XLS/XLSX</span>
					<span class="badge">Auto-clean labels</span>
					<span class="badge">Chart.js insights</span>
				</div>
			</div>
			<div class="hero-side">
				<button class="theme-toggle" id="themeBtn">Toggle Theme</button>
				<form method="post" enctype="multipart/form-data" class="upload">
					<input type="file" name="dataset" accept=".csv,.xls,.xlsx" required />
					<button class="btn" type="submit">Upload + Analyze</button>
				</form>
				{% if error %}
					<p class="error">{{ error }}</p>
				{% endif %}
			</div>
		</section>

		{% if metrics %}
			<section class="dashboard">
				<div class="metrics reveal">
					<div class="card metric"><h3>Total Records</h3><strong>{{ metrics.total_records }}</strong></div>
					<div class="card metric"><h3>Raw Count</h3><strong>{{ metrics.raw_count }}</strong></div>
					<div class="card metric"><h3>Cleaned Count</h3><strong>{{ metrics.cleaned_count }}</strong></div>
					<div class="card metric"><h3>Removed Rows</h3><strong>{{ metrics.removed_count }}</strong></div>
				</div>

				<div class="tabs reveal" role="tablist" aria-label="StressIQ Result Tabs">
					<button class="tab-btn active" data-tab-target="cleaningTab" type="button">Cleaning</button>
					<button class="tab-btn" data-tab-target="visualizationTab" type="button">Visualization</button>
				</div>

				<div class="tab-panel active reveal" id="cleaningTab" role="tabpanel">
					<div class="card section-card">
						<h3 class="section-title">Cleaning Summary</h3>
						<div class="cleaning-facts">
							<div class="fact"><h4>Missing Values Filled</h4><strong>{{ metrics.missing_filled }}</strong></div>
							<div class="fact"><h4>Duplicate Rows Removed</h4><strong>{{ metrics.duplicate_removed }}</strong></div>
							<div class="fact"><h4>Empty Rows Removed</h4><strong>{{ metrics.empty_row_removed }}</strong></div>
						</div>
					</div>

					<div class="table-grid">
						<div class="card section-card">
							<h3 class="section-title">Raw Data Preview</h3>
							<div class="table-wrap">{{ raw_preview_html | safe }}</div>
						</div>

						<div class="card section-card">
							<h3 class="section-title">Cleaned Data Preview</h3>
							<div class="table-wrap">{{ preview_html | safe }}</div>
						</div>
					</div>
				</div>

				<div class="tab-panel reveal" id="visualizationTab" role="tabpanel">
					<div class="two-up">
						<div class="card section-card">
							<div class="section-head">
								<h3 class="section-title">Stress Distribution</h3>
								<div style="display:flex; gap:.5rem; flex-wrap:wrap;">
									<select id="insightSource" class="chart-select" title="Analysis Source">
										<option value="cleaned">Source: Cleaned Data</option>
										<option value="raw">Source: Uncleaned Data</option>
									</select>
									<select id="chartType" class="chart-select">
										<option value="bar">Bar</option>
										<option value="pie">Pie</option>
									</select>
								</div>
							</div>
							<div class="chart-area"><canvas id="stressChart"></canvas></div>
						</div>

						<div class="card section-card">
							<h3 class="section-title">Predicted Stress Profile</h3>
							<span class="stress-pill" id="predictedBadge">{{ predicted_level }}</span>
							<p class="copy" id="sourceCopy">Calculated from cleaned label consistency and class distribution.</p>
							<h3 class="section-title">3 Wellness Tips</h3>
							<ol class="list" id="tipsList">
								{% for tip in wellness_tips %}
									<li>{{ tip }}</li>
								{% endfor %}
							</ol>
						</div>
					</div>

					<div class="card section-card">
						<h3 class="section-title">3 Exercise Recommendations</h3>
						<div id="exerciseList">
							{% for ex in exercises %}
								<div class="exercise-item">
									<div><b>{{ ex.name }}</b></div>
									<div>Duration: {{ ex.duration }}</div>
									<div>Benefit: {{ ex.benefit }}</div>
								</div>
							{% endfor %}
						</div>
					</div>
				</div>
			</section>
		{% endif %}
	</main>

	<script>
		const body = document.body;
		const themeBtn = document.getElementById('themeBtn');
		const savedTheme = localStorage.getItem('stressiq-theme');
		if (savedTheme) {
			body.setAttribute('data-theme', savedTheme);
		}

		themeBtn.addEventListener('click', () => {
			const nextTheme = body.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
			body.setAttribute('data-theme', nextTheme);
			localStorage.setItem('stressiq-theme', nextTheme);
		});

		const tabButtons = document.querySelectorAll('.tab-btn');
		const tabPanels = document.querySelectorAll('.tab-panel');
		tabButtons.forEach((button) => {
			button.addEventListener('click', () => {
				const target = button.getAttribute('data-tab-target');
				tabButtons.forEach((btn) => btn.classList.remove('active'));
				tabPanels.forEach((panel) => panel.classList.remove('active'));
				button.classList.add('active');
				const panel = document.getElementById(target);
				if (panel) {
					panel.classList.add('active');
				}
				if (target === 'visualizationTab' && window.stressChart) {
					setTimeout(() => window.stressChart.resize(), 120);
				}
			});
		});

		const revealEls = document.querySelectorAll('.reveal');
		if (revealEls.length) {
			const observer = new IntersectionObserver((entries) => {
				entries.forEach((entry) => {
					if (entry.isIntersecting) {
						entry.target.classList.add('show');
					}
				});
			}, { threshold: 0.12 });
			revealEls.forEach((el, index) => {
				el.style.transitionDelay = `${index * 120}ms`;
				observer.observe(el);
			});
		}

		{% if chart_data %}
			const labels = {{ chart_labels | tojson }};
			const chartDataBySource = {
				cleaned: {{ chart_data | tojson }},
				raw: {{ raw_chart_data | tojson }}
			};
			const insightDataBySource = {{ insights_by_source | tojson }};
			let activeSource = 'cleaned';
			const ctx = document.getElementById('stressChart').getContext('2d');
			const palette = ['#ff8d4f', '#2bc3bb', '#ffd55e'];
			const predictedBadge = document.getElementById('predictedBadge');
			const tipsList = document.getElementById('tipsList');
			const exerciseList = document.getElementById('exerciseList');
			const sourceCopy = document.getElementById('sourceCopy');

			const renderInsights = (source) => {
				const insight = insightDataBySource[source] || insightDataBySource.cleaned;
				if (!insight) return;
				predictedBadge.textContent = insight.predicted;
				sourceCopy.textContent = source === 'raw'
					? 'Calculated from uploaded uncleaned data (before cleaning).'
					: 'Calculated from cleaned label consistency and class distribution.';
				tipsList.innerHTML = insight.tips.map((tip) => `<li>${tip}</li>`).join('');
				exerciseList.innerHTML = insight.exercises.map((ex) => `
					<div class="exercise-item">
						<div><b>${ex.name}</b></div>
						<div>Duration: ${ex.duration}</div>
						<div>Benefit: ${ex.benefit}</div>
					</div>
				`).join('');
			};

			const chartBaseOptions = {
				responsive: true,
				maintainAspectRatio: false,
				animation: { duration: 850, easing: 'easeOutQuart' },
				plugins: {
					legend: {
						display: true,
						labels: {
							font: { family: 'DM Mono' }
						}
					}
				}
			};

			window.stressChart = new Chart(ctx, {
				type: 'bar',
				data: {
					labels,
					datasets: [{
						label: 'Count',
						data: chartDataBySource.cleaned,
						backgroundColor: palette,
						borderRadius: 10,
					}]
				},
				options: {
					...chartBaseOptions,
					scales: {
						y: {
							beginAtZero: true,
							ticks: { precision: 0, font: { family: 'DM Mono' } }
						},
						x: { ticks: { font: { family: 'DM Mono' } } }
					}
				}
			});

			renderInsights(activeSource);

			document.getElementById('insightSource').addEventListener('change', (event) => {
				activeSource = event.target.value;
				window.stressChart.data.datasets[0].data = chartDataBySource[activeSource] || chartDataBySource.cleaned;
				window.stressChart.update();
				renderInsights(activeSource);
			});

			document.getElementById('chartType').addEventListener('change', (event) => {
				const type = event.target.value;
				window.stressChart.destroy();
				window.stressChart = new Chart(ctx, {
					type,
					data: {
						labels,
						datasets: [{
							label: 'Count',
							data: chartDataBySource[activeSource] || chartDataBySource.cleaned,
							backgroundColor: palette,
							borderRadius: 10
						}]
					},
					options: type === 'pie' ? chartBaseOptions : {
						...chartBaseOptions,
						scales: {
							y: {
								beginAtZero: true,
								ticks: { precision: 0, font: { family: 'DM Mono' } }
							},
							x: { ticks: { font: { family: 'DM Mono' } } }
						}
					}
				});
			});
		{% endif %}
	</script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
		context = {
				"metrics": None,
				"chart_labels": LEVELS,
				"chart_data": None,
				"raw_chart_data": None,
				"preview_html": "",
				"raw_preview_html": "",
				"predicted_level": "Medium",
				"wellness_tips": WELLNESS["Medium"],
				"exercises": EXERCISES["Medium"],
				"insights_by_source": {
						"cleaned": {
								"predicted": "Medium",
								"tips": WELLNESS["Medium"],
								"exercises": EXERCISES["Medium"],
						},
						"raw": {
								"predicted": "Medium",
								"tips": WELLNESS["Medium"],
								"exercises": EXERCISES["Medium"],
						},
				},
				"error": None,
		}

		if request.method == "POST":
				uploaded = request.files.get("dataset")
				if not uploaded or not uploaded.filename:
						context["error"] = "Please select a CSV or Excel file to continue."
						return render_template_string(PAGE, **context)

				try:
						df = parse_upload(uploaded.filename, uploaded.read())
						raw_preview = df.head(12).copy()
						raw_chart_data, raw_predicted = stress_distribution_and_prediction(df)
						cleaned, metrics, predicted_level = clean_dataset(df)

						distribution = cleaned["Stress_Level"].value_counts().reindex(LEVELS, fill_value=0)
						preview = cleaned.head(12).copy()

						context.update(
								{
										"metrics": metrics,
										"chart_data": distribution.tolist(),
										"raw_chart_data": raw_chart_data,
										"raw_preview_html": raw_preview.to_html(index=False, classes="preview-table", border=0),
										"preview_html": preview.to_html(index=False, classes="preview-table", border=0),
										"predicted_level": predicted_level,
										"wellness_tips": WELLNESS[predicted_level],
										"exercises": EXERCISES[predicted_level],
										"insights_by_source": {
												"cleaned": {
														"predicted": predicted_level,
														"tips": WELLNESS[predicted_level],
														"exercises": EXERCISES[predicted_level],
												},
												"raw": {
														"predicted": raw_predicted,
														"tips": WELLNESS[raw_predicted],
														"exercises": EXERCISES[raw_predicted],
												},
										},
								}
						)
				except Exception as exc:  # pragma: no cover
						context["error"] = f"Failed to process file: {exc}"

		return render_template_string(PAGE, **context)


if __name__ == "__main__":
		app.run(debug=True)
