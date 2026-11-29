"""F5 Studio — Modern interface for voice synthesis, dubbing, video editing, and AI direction."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from nicegui import run, ui

from f5_tts.studio import chatterbox_backend as chatterbox
from f5_tts.studio import qwen3_tts_backend as qwen3_tts
from f5_tts.studio.app import register_pages as register_core_pages
from f5_tts.studio.file_pages import format_bytes, format_time
from f5_tts.studio.i18n import INTERFACE_LANGUAGES
from f5_tts.studio.montage import asset_kind
from f5_tts.studio.montage_page import EDITOR_PATH, send_to_video_editor
from f5_tts.studio.service import StudioService
from f5_tts.studio.studio_ai_director import (
    API_KEY_URLS,
    MODEL_PRESETS,
    PROVIDER_LABELS,
    ask_director,
    clear_review_key,
    list_ollama_models,
    load_director_prefs,
    provider_status,
    save_director_prefs,
    test_provider_connection,
)


HEAD_HTML_V2 = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">
<script>
(function() {
  try {
    var saved = localStorage.getItem('f5_studio_v2_theme') || 'dark';
    document.documentElement.dataset.v2Theme = saved;
    if (saved === 'dark') {
      document.documentElement.classList.add('v2-dark-root');
    }
  } catch (e) {}
})();
window.__f5v2ApplyTheme = function(theme) {
  var isDark = theme === 'dark';
  try { localStorage.setItem('f5_studio_v2_theme', theme); } catch (e) {}
  document.documentElement.dataset.v2Theme = theme;
  document.documentElement.classList.toggle('v2-dark-root', isDark);
  if (document.body) {
    document.body.classList.toggle('v2-dark', isDark);
    document.body.classList.toggle('v2-light', !isDark);
    document.body.classList.toggle('body--dark', isDark);
    document.body.classList.toggle('body--light', !isDark);
  }
  if (window.Quasar && window.Quasar.Dark) {
    window.Quasar.Dark.set(isDark);
  }
};
window.__f5v2ToggleTheme = function() {
  var cur = document.documentElement.dataset.v2Theme || 'dark';
  var next = cur === 'dark' ? 'light' : 'dark';
  window.__f5v2ApplyTheme(next);
  return next;
};
document.addEventListener('DOMContentLoaded', function() {
  window.__f5v2ApplyTheme(document.documentElement.dataset.v2Theme || 'dark');
});
</script>
"""


CSS_V2 = """
:root {
  --v2-font-sans: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  --v2-font-display: 'Plus Jakarta Sans', 'Inter', system-ui, sans-serif;
  --v2-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;

  /* Light Editorial Theme */
  --v2-bg: #f4f6f9;
  --v2-surface: #ffffff;
  --v2-surface-2: #f8fafc;
  --v2-surface-hover: #f1f5f9;
  --v2-sidebar-bg: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
  --v2-sidebar-border: rgba(15, 23, 42, 0.08);
  --v2-sidebar-text: #475569;
  --v2-sidebar-text-strong: #0f172a;
  --v2-sidebar-muted: #94a3b8;
  --v2-sidebar-hover: rgba(15, 23, 42, 0.045);
  --v2-sidebar-active-bg: #ffffff;
  --v2-sidebar-active-border: rgba(13, 148, 136, 0.30);
  --v2-sidebar-active-shadow: 0 4px 14px -4px rgba(15, 23, 42, 0.10), 0 0 0 1px rgba(20, 184, 166, 0.12);
  --v2-sidebar-ico-bg: rgba(15, 23, 42, 0.045);
  --v2-sidebar-footer-card: #ffffff;
  --v2-header-bg: rgba(255, 255, 255, 0.82);
  --v2-border: rgba(15, 23, 42, 0.09);
  --v2-border-strong: rgba(15, 23, 42, 0.16);
  --v2-text: #0f172a;
  --v2-text-soft: #334155;
  --v2-muted: #64748b;
  --v2-accent: #0d9488;
  --v2-accent-bright: #14b8a6;
  --v2-accent-soft: rgba(13, 148, 136, 0.10);
  --v2-accent-glow: rgba(20, 184, 166, 0.22);
  --v2-shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 12px rgba(15, 23, 42, 0.03);
  --v2-shadow-md: 0 10px 28px -8px rgba(15, 23, 42, 0.10);
  --v2-hero-bg: linear-gradient(125deg, #0b2530 0%, #0f4c54 52%, #136f73 100%);
  --v2-input-bg: #ffffff;
  color-scheme: light;
}

html.v2-dark-root,
body.v2-dark {
  /* Obsidian Pro Audio Workstation Theme */
  --v2-bg: #090d13;
  --v2-surface: #111822;
  --v2-surface-2: #16202e;
  --v2-surface-hover: #1c2838;
  --v2-sidebar-bg: radial-gradient(ellipse 140% 34% at 15% 0%, rgba(20, 184, 166, 0.14), transparent 65%),
                   radial-gradient(ellipse 120% 28% at 90% 100%, rgba(56, 189, 248, 0.09), transparent 65%),
                   linear-gradient(180deg, #0b1019 0%, #080c13 100%);
  --v2-sidebar-border: rgba(148, 163, 184, 0.11);
  --v2-sidebar-text: #94a3b8;
  --v2-sidebar-text-strong: #f8fafc;
  --v2-sidebar-muted: #64748b;
  --v2-sidebar-hover: rgba(148, 163, 184, 0.08);
  --v2-sidebar-active-bg: linear-gradient(95deg, rgba(20, 184, 166, 0.20) 0%, rgba(56, 189, 248, 0.08) 100%);
  --v2-sidebar-active-border: rgba(45, 212, 191, 0.36);
  --v2-sidebar-active-shadow: 0 8px 22px -10px rgba(20, 184, 166, 0.55);
  --v2-sidebar-ico-bg: rgba(148, 163, 184, 0.08);
  --v2-sidebar-footer-card: rgba(17, 24, 34, 0.78);
  --v2-header-bg: rgba(11, 16, 24, 0.80);
  --v2-border: rgba(148, 163, 184, 0.13);
  --v2-border-strong: rgba(148, 163, 184, 0.24);
  --v2-text: #eef3f9;
  --v2-text-soft: #cbd5e1;
  --v2-muted: #8b9bb0;
  --v2-accent: #14b8a6;
  --v2-accent-bright: #2dd4bf;
  --v2-accent-soft: rgba(20, 184, 166, 0.14);
  --v2-accent-glow: rgba(45, 212, 191, 0.25);
  --v2-shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35), 0 6px 18px rgba(0, 0, 0, 0.22);
  --v2-shadow-md: 0 14px 36px -10px rgba(0, 0, 0, 0.55);
  --v2-hero-bg: radial-gradient(circle at 85% 20%, rgba(45, 212, 191, 0.22), transparent 52%),
                linear-gradient(135deg, #0d1d29 0%, #103240 55%, #0e2432 100%);
  --v2-input-bg: #0d141e;
  color-scheme: dark;
}

body {
  background: var(--v2-bg) !important;
  color: var(--v2-text) !important;
  font-family: var(--v2-font-sans);
  -webkit-font-smoothing: antialiased;
  transition: background-color 0.2s ease, color 0.2s ease;
}

/* Scrollbar polish */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.25); border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: rgba(148, 163, 184, 0.42); }

/* Sidebar — Adaptive Studio Navigation Rail */
.v2-drawer.q-drawer {
  background: var(--v2-sidebar-bg) !important;
  color: var(--v2-sidebar-text) !important;
  border-right: 1px solid var(--v2-sidebar-border) !important;
  transition: background 0.25s ease, border-color 0.25s ease;
}
.v2-drawer .q-drawer__content {
  display: flex;
  flex-direction: column;
  overflow: hidden;
  padding: 14px 12px 12px;
}
.v2-brand {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 6px 8px 10px;
  margin-bottom: 6px;
  border-radius: 14px;
  cursor: pointer;
  transition: background-color 0.18s ease, transform 0.18s ease;
}
.v2-brand:hover {
  background: var(--v2-sidebar-hover);
}
.v2-brand-mark {
  width: 34px;
  height: 34px;
  border-radius: 11px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  color: #ffffff;
  background: linear-gradient(135deg, #14b8a6 0%, #0ea5e9 58%, #8b5cf6 100%);
  box-shadow: 0 6px 18px -4px rgba(20, 184, 166, 0.55), inset 0 1px 1px rgba(255, 255, 255, 0.35);
  transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.22s ease;
}
.v2-brand:hover .v2-brand-mark {
  transform: scale(1.06) rotate(-2deg);
  box-shadow: 0 10px 24px -4px rgba(20, 184, 166, 0.72), inset 0 1px 2px rgba(255, 255, 255, 0.45);
}
.v2-brand-title {
  font-family: var(--v2-font-display);
  font-size: 15px;
  font-weight: 800;
  letter-spacing: -0.025em;
  line-height: 1.1;
  color: var(--v2-sidebar-text-strong);
}
.v2-brand-sub {
  font-size: 10.5px;
  color: var(--v2-sidebar-muted);
  line-height: 1.2;
}
.v2-version-pill {
  font-family: var(--v2-font-mono);
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.08em;
  padding: 2px 7px;
  border-radius: 999px;
  color: var(--v2-accent-bright);
  background: var(--v2-accent-soft);
  border: 1px solid rgba(45, 212, 191, 0.28);
}
.v2-live-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: #2dd4bf;
  box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.22);
  animation: v2-pulse 2.4s ease-in-out infinite;
  flex-shrink: 0;
}
@keyframes v2-pulse {
  0%, 100% { box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.20); }
  50% { box-shadow: 0 0 0 6px rgba(45, 212, 191, 0.05); }
}

.v2-nav-scroll {
  flex: 1 1 auto;
  overflow-y: auto;
  padding: 2px 2px 8px 0;
}
.v2-nav-scroll::-webkit-scrollbar { width: 4px; }
.v2-nav-scroll::-webkit-scrollbar-thumb { background: transparent; border-radius: 999px; }
.v2-nav-scroll:hover::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.28); }

.v2-nav-divider {
  height: 1px;
  width: 100%;
  background: var(--v2-sidebar-border);
  margin: 8px 0 4px;
}
.v2-nav-group {
  color: var(--v2-sidebar-muted);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  padding: 12px 10px 5px;
  user-select: none;
}
.v2-nav-item {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 8px;
  margin: 1.5px 0;
  border-radius: 12px;
  cursor: pointer;
  color: var(--v2-sidebar-text);
  font-size: 13px;
  font-weight: 500;
  border: 1px solid transparent;
  user-select: none;
  transition: background 0.18s ease, color 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease, transform 0.18s ease;
}
.v2-nav-item:hover {
  background: var(--v2-sidebar-hover);
  color: var(--v2-sidebar-text-strong);
}
.v2-nav-ico {
  width: 26px;
  height: 26px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  background: var(--v2-sidebar-ico-bg);
  color: var(--v2-sidebar-text);
  transition: background 0.18s ease, color 0.18s ease, transform 0.18s ease, box-shadow 0.18s ease;
}
.v2-nav-item:hover .v2-nav-ico {
  color: var(--v2-accent-bright);
  background: var(--v2-accent-soft);
  transform: scale(1.05);
}
.v2-nav-item.v2-nav-active {
  background: var(--v2-sidebar-active-bg);
  border-color: var(--v2-sidebar-active-border);
  color: var(--v2-sidebar-text-strong);
  font-weight: 600;
  box-shadow: var(--v2-sidebar-active-shadow);
}
.v2-nav-item.v2-nav-active .v2-nav-ico {
  background: linear-gradient(135deg, #14b8a6, #0ea5e9);
  color: #ffffff;
  box-shadow: 0 4px 12px -3px rgba(20, 184, 166, 0.55);
}
.v2-nav-dot {
  width: 6px;
  height: 6px;
  border-radius: 999px;
  background: #2dd4bf;
  box-shadow: 0 0 8px rgba(45, 212, 191, 0.80);
  margin-left: auto;
  flex-shrink: 0;
}

.v2-sidebar-footer {
  border-top: 1px solid var(--v2-sidebar-border);
  padding-top: 10px;
  margin-top: 6px;
}
.v2-gpu-pill {
  background: var(--v2-sidebar-footer-card);
  border: 1px solid var(--v2-sidebar-border);
  border-radius: 12px;
  padding: 9px 11px;
  transition: border-color 0.18s ease;
}
.v2-gpu-pill:hover {
  border-color: rgba(45, 212, 191, 0.35);
}
.v2-gpu-text {
  font-family: var(--v2-font-mono);
  font-size: 11px;
  color: var(--v2-sidebar-text-strong);
}

/* Glassmorphic Header */
.v2-header.q-header {
  background: var(--v2-header-bg) !important;
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  color: var(--v2-text) !important;
  border-bottom: 1px solid var(--v2-border) !important;
  box-shadow: none !important;
}
.v2-search-trigger {
  background: var(--v2-surface-2) !important;
  border: 1px solid var(--v2-border) !important;
  color: var(--v2-muted) !important;
  border-radius: 10px !important;
  padding: 4px 12px !important;
  min-height: 34px !important;
  font-size: 13px !important;
  transition: border-color 0.18s ease, background-color 0.18s ease;
}
.v2-search-trigger:hover {
  border-color: var(--v2-accent) !important;
  color: var(--v2-text) !important;
}
.v2-kbd {
  font-family: var(--v2-font-mono);
  font-size: 10px;
  padding: 2px 6px;
  border-radius: 6px;
  background: var(--v2-surface);
  border: 1px solid var(--v2-border-strong);
  color: var(--v2-muted);
}
.v2-classic-pill {
  background: var(--v2-accent-soft) !important;
  border: 1px solid rgba(20, 184, 166, 0.28) !important;
  color: var(--v2-accent-bright) !important;
  border-radius: 999px !important;
  font-size: 12px !important;
  font-weight: 600 !important;
  padding: 4px 12px !important;
  min-height: 30px !important;
}

/* Core Typography & Shared Studio Classes */
.studio-title {
  font-family: var(--v2-font-display) !important;
  font-size: 28px !important;
  font-weight: 800 !important;
  letter-spacing: -0.03em !important;
  line-height: 1.2 !important;
  color: var(--v2-text);
}
.studio-hero .studio-title { color: #ffffff !important; }
.studio-muted {
  color: var(--v2-muted) !important;
}
.studio-hero {
  background: var(--v2-hero-bg) !important;
  color: #f8fafc !important;
  border: 1px solid rgba(45, 212, 191, 0.22) !important;
  border-radius: 20px !important;
  padding: 28px 30px !important;
  box-shadow: var(--v2-shadow-md) !important;
  position: relative;
  overflow: hidden;
}
.studio-hero .studio-muted {
  color: rgba(226, 232, 240, 0.80) !important;
}
.studio-card {
  background: var(--v2-surface) !important;
  color: var(--v2-text) !important;
  border: 1px solid var(--v2-border) !important;
  border-radius: 16px !important;
  box-shadow: var(--v2-shadow-sm) !important;
  padding: 22px !important;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.studio-card:hover {
  border-color: var(--v2-border-strong) !important;
}
.studio-tool-card {
  background: var(--v2-surface-2) !important;
  color: var(--v2-text) !important;
  border: 1px solid var(--v2-border) !important;
  border-radius: 14px !important;
  box-shadow: none !important;
  transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease;
}
.studio-tool-card:hover {
  transform: translateY(-2px);
  border-color: rgba(20, 184, 166, 0.45) !important;
  background: var(--v2-surface-hover) !important;
  box-shadow: var(--v2-shadow-md) !important;
}

/* V2 Bento Hub Cards */
.v2-bento {
  background: var(--v2-surface) !important;
  border: 1px solid var(--v2-border) !important;
  border-radius: 16px !important;
  padding: 18px !important;
  cursor: pointer;
  transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}
.v2-bento:hover {
  transform: translateY(-3px);
  border-color: rgba(20, 184, 166, 0.50) !important;
  box-shadow: 0 14px 32px -10px rgba(13, 148, 136, 0.24) !important;
}
.v2-icon-box {
  width: 42px;
  height: 42px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--v2-accent-soft);
  border: 1px solid rgba(20, 184, 166, 0.24);
  color: var(--v2-accent-bright);
  flex-shrink: 0;
}
.v2-chip {
  font-family: var(--v2-font-mono);
  font-size: 11px;
  padding: 4px 10px;
  border-radius: 999px;
  background: rgba(15, 23, 42, 0.45);
  border: 1px solid rgba(45, 212, 191, 0.28);
  color: #ccfbf1;
}

/* Quasar Component Polish (Both Themes) */
.q-field { width: 100%; }
.q-field--outlined .q-field__control {
  border-radius: 11px !important;
  background: var(--v2-input-bg);
}
.q-field--outlined .q-field__control:before {
  border-color: var(--v2-border-strong) !important;
}
.q-field--outlined:hover .q-field__control:before {
  border-color: var(--v2-accent) !important;
}
.q-btn {
  border-radius: 10px !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em;
}
.q-stepper {
  background: var(--v2-surface) !important;
  color: var(--v2-text) !important;
  box-shadow: var(--v2-shadow-sm) !important;
  border: 1px solid var(--v2-border) !important;
  border-radius: 16px !important;
  width: 100%;
}
.q-uploader {
  background: var(--v2-surface-2) !important;
  color: var(--v2-text) !important;
  box-shadow: none !important;
  border: 1.5px dashed rgba(20, 184, 166, 0.45) !important;
  border-radius: 14px !important;
  width: 100%;
}
.q-expansion-item {
  border: 1px solid var(--v2-border);
  border-radius: 12px;
  overflow: hidden;
  background: var(--v2-surface-2);
}
.q-separator {
  background: var(--v2-border) !important;
}
audio {
  border-radius: 10px;
  height: 40px;
}

/* Deep Dark-Mode Overrides for Existing Sub-pages (prevents light utility clashes) */
body.v2-dark .q-page-container,
body.v2-dark .q-page {
  background: var(--v2-bg) !important;
  color: var(--v2-text) !important;
}
body.v2-dark .q-card {
  background: var(--v2-surface);
  color: var(--v2-text);
}
body.v2-dark .q-menu,
body.v2-dark .q-dialog__inner > .q-card {
  background: #141d29 !important;
  color: var(--v2-text) !important;
  border: 1px solid var(--v2-border-strong);
  border-radius: 14px !important;
}
body.v2-dark .q-field__native,
body.v2-dark .q-field__input,
body.v2-dark .q-field__label,
body.v2-dark .q-item__label {
  color: var(--v2-text) !important;
}
body.v2-dark .q-field__label {
  color: var(--v2-muted) !important;
}
body.v2-dark .q-table,
body.v2-dark .q-table__container,
body.v2-dark .q-tab-panels {
  background: var(--v2-surface) !important;
  color: var(--v2-text) !important;
}
body.v2-dark .q-uploader__header {
  background: #134e4a !important;
}
body.v2-dark .q-uploader__list {
  background: var(--v2-surface-2) !important;
}
body.v2-dark .bg-white,
body.v2-dark .bg-slate-50,
body.v2-dark .bg-gray-50 {
  background-color: var(--v2-surface-2) !important;
  color: var(--v2-text) !important;
}
body.v2-dark .bg-slate-100,
body.v2-dark .bg-gray-100 {
  background-color: var(--v2-surface-hover) !important;
  color: var(--v2-text) !important;
}
body.v2-dark .bg-teal-50 {
  background-color: rgba(20, 184, 166, 0.12) !important;
}
body.v2-dark .bg-amber-50,
body.v2-dark .bg-orange-50 {
  background-color: rgba(245, 158, 11, 0.12) !important;
}
body.v2-dark .text-slate-600,
body.v2-dark .text-slate-700,
body.v2-dark .text-slate-800,
body.v2-dark .text-slate-900,
body.v2-dark .text-gray-700,
body.v2-dark .text-gray-800 {
  color: var(--v2-text-soft) !important;
}
body.v2-dark .text-teal-900,
body.v2-dark .text-teal-800 {
  color: #5eead4 !important;
}
body.v2-dark .text-orange-900,
body.v2-dark .text-amber-900 {
  color: #fcd34d !important;
}
body.v2-dark .border,
body.v2-dark .border-slate-200,
body.v2-dark .border-gray-200 {
  border-color: var(--v2-border) !important;
}
body.v2-dark a {
  color: #5eead4;
}

/* Command Palette */
.v2-palette-card {
  width: 560px;
  max-width: 92vw;
  background: var(--v2-surface) !important;
  border: 1px solid var(--v2-border-strong) !important;
  border-radius: 18px !important;
  padding: 16px !important;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45) !important;
}
.v2-palette-item {
  width: 100%;
  justify-content: flex-start !important;
  padding: 10px 12px !important;
  border-radius: 10px !important;
  color: var(--v2-text) !important;
}
.v2-palette-item:hover {
  background: var(--v2-accent-soft) !important;
}

@media (max-width: 720px) {
  .studio-card, .studio-hero { padding: 16px !important; }
  .studio-title { font-size: 23px !important; }
}

/* ===== Cinematic Stage, Aurora & Central AI Console ===== */
.v2-hero-stage {
  position: relative;
  border-radius: 26px;
  padding: 42px 24px 34px;
  overflow: hidden;
  border: 1px solid rgba(45, 212, 191, 0.20);
  background: radial-gradient(ellipse 80% 60% at 50% 0%, rgba(20, 184, 166, 0.16), transparent 65%),
              radial-gradient(ellipse 60% 50% at 85% 90%, rgba(56, 189, 248, 0.12), transparent 65%),
              radial-gradient(ellipse 55% 45% at 15% 85%, rgba(139, 92, 246, 0.11), transparent 65%),
              var(--v2-surface);
  box-shadow: var(--v2-shadow-md);
}
body.v2-dark .v2-hero-stage {
  background: radial-gradient(ellipse 80% 60% at 50% -5%, rgba(20, 184, 166, 0.22), transparent 62%),
              radial-gradient(ellipse 60% 55% at 88% 92%, rgba(56, 189, 248, 0.16), transparent 60%),
              radial-gradient(ellipse 55% 50% at 12% 88%, rgba(124, 58, 237, 0.14), transparent 60%),
              linear-gradient(180deg, #0b111b 0%, #090e16 100%);
}
.v2-hero-stage::before {
  content: "";
  position: absolute;
  inset: 0;
  background-image: radial-gradient(rgba(148, 163, 184, 0.14) 1px, transparent 1px);
  background-size: 26px 26px;
  mask-image: radial-gradient(ellipse 75% 75% at 50% 35%, black 35%, transparent 100%);
  -webkit-mask-image: radial-gradient(ellipse 75% 75% at 50% 35%, black 35%, transparent 100%);
  pointer-events: none;
}
.v2-aurora-orb {
  position: absolute;
  border-radius: 999px;
  filter: blur(68px);
  opacity: 0.34;
  pointer-events: none;
  will-change: transform;
}
.v2-aurora-1 {
  width: 340px; height: 340px;
  top: -120px; left: 12%;
  background: radial-gradient(circle, #14b8a6, transparent 70%);
  animation: v2-float-a 14s ease-in-out infinite;
}
.v2-aurora-2 {
  width: 300px; height: 300px;
  bottom: -110px; right: 10%;
  background: radial-gradient(circle, #38bdf8, transparent 70%);
  animation: v2-float-b 18s ease-in-out infinite;
}
.v2-aurora-3 {
  width: 240px; height: 240px;
  top: 25%; right: 24%;
  background: radial-gradient(circle, #8b5cf6, transparent 70%);
  opacity: 0.22;
  animation: v2-float-a 21s ease-in-out infinite reverse;
}
@keyframes v2-float-a {
  0%, 100% { transform: translate3d(0, 0, 0) scale(1); }
  50% { transform: translate3d(38px, 24px, 0) scale(1.12); }
}
@keyframes v2-float-b {
  0%, 100% { transform: translate3d(0, 0, 0) scale(1); }
  50% { transform: translate3d(-42px, -22px, 0) scale(1.09); }
}

.v2-shimmer-title {
  font-family: var(--v2-font-display) !important;
  font-size: clamp(26px, 4vw, 40px) !important;
  font-weight: 800 !important;
  letter-spacing: -0.035em !important;
  line-height: 1.15 !important;
  background: linear-gradient(95deg, var(--v2-text) 0%, #2dd4bf 38%, #38bdf8 65%, var(--v2-text) 100%);
  background-size: 220% auto;
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  animation: v2-shimmer 7s linear infinite;
}
@keyframes v2-shimmer {
  0% { background-position: 0% center; }
  100% { background-position: 220% center; }
}

/* Floating Luminous Omni-Console */
.v2-omni-wrap {
  position: relative;
  width: 100%;
  max-width: 860px;
  margin: 0 auto;
  padding: 1.5px;
  border-radius: 22px;
  background: linear-gradient(125deg, rgba(45, 212, 191, 0.55), rgba(56, 189, 248, 0.32), rgba(139, 92, 246, 0.42), rgba(45, 212, 191, 0.55));
  background-size: 260% 260%;
  animation: v2-border-flow 8s ease infinite;
  box-shadow: 0 20px 50px -18px rgba(13, 148, 136, 0.36);
  transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.v2-omni-wrap:focus-within {
  box-shadow: 0 24px 64px -14px rgba(20, 184, 166, 0.48), 0 0 0 1px rgba(45, 212, 191, 0.35);
  transform: translateY(-1px);
}
@keyframes v2-border-flow {
  0%, 100% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
}
.v2-omni-inner {
  width: 100%;
  border-radius: 20.5px;
  background: rgba(255, 255, 255, 0.94);
  backdrop-filter: blur(20px);
  -webkit-backdrop-filter: blur(20px);
  padding: 16px 18px 14px;
}
body.v2-dark .v2-omni-inner {
  background: rgba(13, 19, 29, 0.92);
}

.v2-mode-pill {
  border-radius: 999px !important;
  font-size: 12px !important;
  font-weight: 600 !important;
  padding: 4px 12px !important;
  min-height: 30px !important;
  color: var(--v2-muted) !important;
  border: 1px solid transparent;
  transition: all 0.18s ease;
}
.v2-mode-pill:hover {
  color: var(--v2-text) !important;
  background: var(--v2-surface-hover) !important;
}
.v2-mode-pill-active {
  background: linear-gradient(95deg, rgba(20, 184, 166, 0.24), rgba(56, 189, 248, 0.16)) !important;
  border-color: rgba(45, 212, 191, 0.45) !important;
  color: var(--v2-accent-bright) !important;
  box-shadow: 0 0 16px rgba(20, 184, 166, 0.18);
}

.v2-send-btn {
  background: linear-gradient(120deg, #0d9488, #14b8a6, #06b6d4) !important;
  background-size: 180% 180%;
  color: #ffffff !important;
  border-radius: 12px !important;
  padding: 6px 18px !important;
  box-shadow: 0 8px 22px -6px rgba(20, 184, 166, 0.55);
  transition: transform 0.18s ease, box-shadow 0.18s ease, background-position 0.3s ease;
}
.v2-send-btn:hover {
  transform: translateY(-1px);
  background-position: right center;
  box-shadow: 0 12px 28px -6px rgba(20, 184, 166, 0.72);
}

.v2-suggest-chip {
  background: var(--v2-surface-2) !important;
  border: 1px solid var(--v2-border) !important;
  color: var(--v2-text-soft) !important;
  border-radius: 999px !important;
  font-size: 12px !important;
  padding: 5px 12px !important;
  min-height: 30px !important;
  transition: transform 0.16s ease, border-color 0.16s ease, background-color 0.16s ease;
}
.v2-suggest-chip:hover {
  transform: translateY(-2px);
  border-color: rgba(45, 212, 191, 0.48) !important;
  background: var(--v2-accent-soft) !important;
  color: var(--v2-text) !important;
}

/* Animated Equalizer Bars while AI thinks or generates audio */
.v2-eq {
  display: inline-flex;
  align-items: flex-end;
  gap: 3px;
  height: 16px;
}
.v2-eq span {
  width: 3px;
  border-radius: 999px;
  background: linear-gradient(180deg, #2dd4bf, #38bdf8);
  animation: v2-eq-bounce 0.9s ease-in-out infinite;
}
.v2-eq span:nth-child(2) { animation-delay: 0.15s; }
.v2-eq span:nth-child(3) { animation-delay: 0.30s; }
.v2-eq span:nth-child(4) { animation-delay: 0.45s; }
.v2-eq span:nth-child(5) { animation-delay: 0.60s; }
@keyframes v2-eq-bounce {
  0%, 100% { height: 4px; opacity: 0.55; }
  50% { height: 16px; opacity: 1; }
}

.v2-fade-up {
  animation: v2-fade-up-kf 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}
@keyframes v2-fade-up-kf {
  from { opacity: 0; transform: translateY(12px); }
  to { opacity: 1; transform: translateY(0); }
}

.v2-status-dot {
  width: 8px; height: 8px; border-radius: 999px; display: inline-block;
}
.v2-status-ready { background: #2dd4bf; box-shadow: 0 0 8px rgba(45, 212, 191, 0.65); }
.v2-status-warn { background: #f59e0b; box-shadow: 0 0 8px rgba(245, 158, 11, 0.55); }

/* ===== Studio Hub & Audio Workspace Components ===== */
.v2-greeting-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 5px 13px;
  border-radius: 999px;
  background: var(--v2-surface-2);
  border: 1px solid var(--v2-border);
  font-size: 12px;
  font-weight: 500;
  color: var(--v2-text-soft);
  backdrop-filter: blur(10px);
}
.v2-quick-tile {
  background: var(--v2-surface);
  border: 1px solid var(--v2-border);
  border-radius: 16px;
  padding: 14px 12px;
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  gap: 10px;
  cursor: pointer;
  transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.2s ease, box-shadow 0.2s ease, background-color 0.2s ease;
}
.v2-quick-tile:hover {
  transform: translateY(-3px);
  border-color: rgba(45, 212, 191, 0.48);
  box-shadow: 0 12px 28px -12px rgba(20, 184, 166, 0.34);
  background: var(--v2-surface-hover);
}
.v2-tile-icon {
  width: 44px;
  height: 44px;
  border-radius: 13px;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: transform 0.22s ease;
}
.v2-quick-tile:hover .v2-tile-icon {
  transform: scale(1.08);
}
.v2-tone-teal { background: rgba(20, 184, 166, 0.16); color: #2dd4bf; border: 1px solid rgba(45, 212, 191, 0.26); }
.v2-tone-violet { background: rgba(139, 92, 246, 0.16); color: #a78bfa; border: 1px solid rgba(167, 139, 250, 0.26); }
.v2-tone-sky { background: rgba(56, 189, 248, 0.16); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.26); }
.v2-tone-amber { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(251, 191, 36, 0.26); }
.v2-tone-rose { background: rgba(244, 63, 94, 0.15); color: #fb7185; border: 1px solid rgba(251, 113, 133, 0.25); }
.v2-tone-emerald { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.26); }

/* Procedural Voice Orb Avatars */
.v2-voice-orb {
  border-radius: 999px;
  flex-shrink: 0;
  position: relative;
  box-shadow: inset 0 2px 5px rgba(255, 255, 255, 0.42), inset 0 -3px 6px rgba(0, 0, 0, 0.25), 0 4px 12px -3px rgba(0, 0, 0, 0.35);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.v2-voice-orb-sm { width: 22px; height: 22px; }
.v2-voice-orb-md { width: 38px; height: 38px; }
.v2-voice-orb-lg { width: 42px; height: 42px; }

.v2-voice-row, .v2-recent-row {
  background: var(--v2-surface-2);
  border: 1px solid var(--v2-border);
  border-radius: 14px;
  padding: 10px 12px;
  transition: border-color 0.18s ease, background-color 0.18s ease, transform 0.18s ease;
}
.v2-voice-row:hover, .v2-recent-row:hover {
  border-color: rgba(45, 212, 191, 0.40);
  background: var(--v2-surface-hover);
}
.v2-voice-row:hover .v2-voice-orb {
  transform: scale(1.07);
}
.v2-row-playing {
  border-color: rgba(45, 212, 191, 0.55) !important;
  background: linear-gradient(95deg, rgba(20, 184, 166, 0.12), transparent) !important;
}
.v2-play-btn {
  width: 34px !important;
  height: 34px !important;
  min-width: 34px !important;
  min-height: 34px !important;
  border-radius: 999px !important;
  background: var(--v2-surface) !important;
  border: 1px solid var(--v2-border) !important;
  color: var(--v2-text) !important;
  transition: all 0.16s ease !important;
}
.v2-play-btn:hover {
  background: #14b8a6 !important;
  border-color: #2dd4bf !important;
  color: #ffffff !important;
  transform: scale(1.06);
}

/* Sticky Bottom Audio Player Dock */
.v2-player-dock {
  position: sticky;
  bottom: 14px;
  z-index: 40;
  width: 100%;
  border-radius: 20px;
  padding: 12px 16px;
  background: rgba(255, 255, 255, 0.90);
  border: 1px solid rgba(20, 184, 166, 0.35);
  backdrop-filter: blur(22px);
  -webkit-backdrop-filter: blur(22px);
  box-shadow: 0 20px 50px -15px rgba(15, 23, 42, 0.35), 0 0 0 1px rgba(45, 212, 191, 0.12);
}
body.v2-dark .v2-player-dock {
  background: rgba(13, 19, 29, 0.90);
  box-shadow: 0 24px 56px -14px rgba(0, 0, 0, 0.65), 0 0 24px -8px rgba(20, 184, 166, 0.35);
}

.v2-tts-btn {
  background: linear-gradient(120deg, #0f172a, #1e293b) !important;
  color: #ffffff !important;
  border: 1px solid rgba(148, 163, 184, 0.30) !important;
  border-radius: 12px !important;
  padding: 6px 16px !important;
  transition: transform 0.18s ease, box-shadow 0.18s ease;
}
body.v2-dark .v2-tts-btn {
  background: linear-gradient(120deg, #f8fafc, #e2e8f0) !important;
  color: #090d14 !important;
  border-color: rgba(255, 255, 255, 0.5) !important;
}
.v2-tts-btn:hover {
  transform: translateY(-1px);
  box-shadow: 0 10px 24px -8px rgba(45, 212, 191, 0.45);
}

@media (prefers-reduced-motion: reduce) {
  .v2-nav-item, .v2-nav-ico, .v2-brand-mark, .v2-bento, .v2-brand, .v2-live-dot, .studio-tool-card,
  .v2-aurora-orb, .v2-shimmer-title, .v2-omni-wrap, .v2-eq span, .v2-fade-up,
  .v2-quick-tile, .v2-tile-icon, .v2-voice-orb, .v2-play-btn {
    animation: none !important;
    transition: none !important;
  }
}
"""

_VOICE_ORB_PALETTES = (
    "radial-gradient(circle at 30% 28%, #5eead4 0%, #14b8a6 42%, #0284c7 85%, #1e1b4b 100%)",
    "radial-gradient(circle at 30% 28%, #c4b5fd 0%, #8b5cf6 42%, #ec4899 84%, #3b0764 100%)",
    "radial-gradient(circle at 30% 28%, #fde68a 0%, #f59e0b 42%, #f43f5e 85%, #4c0519 100%)",
    "radial-gradient(circle at 30% 28%, #93c5fd 0%, #3b82f6 42%, #6366f1 84%, #172554 100%)",
    "radial-gradient(circle at 30% 28%, #6ee7b7 0%, #10b981 42%, #0d9488 85%, #022c22 100%)",
    "radial-gradient(circle at 30% 28%, #fda4af 0%, #fb7185 40%, #a855f7 85%, #311042 100%)",
    "radial-gradient(circle at 30% 28%, #bae6fd 0%, #38bdf8 42%, #2dd4bf 84%, #083344 100%)",
    "radial-gradient(circle at 30% 28%, #fed7aa 0%, #fb923c 42%, #db2777 85%, #4a044e 100%)",
)


def _voice_orb_style(seed: str) -> str:
    digest = hashlib.sha256((seed or "voice").encode("utf-8")).digest()
    bg = _VOICE_ORB_PALETTES[digest[0] % len(_VOICE_ORB_PALETTES)]
    return f"background:{bg};"


def _time_greeting() -> str:
    hour = datetime.now().hour
    if 5 <= hour < 12:
        return "Bom dia"
    if 12 <= hour < 18:
        return "Boa tarde"
    return "Boa noite"


# Streamlined workflow-first navigation order
NAV_GROUPS_V2 = [
    (
        "INÍCIO",
        [
            ("Painel inicial", "space_dashboard", "/", "Visão geral, console de IA e criações recentes"),
        ],
    ),
    (
        "VOZ & ROTEIRO",
        [
            ("Criar áudio", "graphic_eq", "/create", "Gerar narração com F5-TTS, Chatterbox ou Qwen3-TTS"),
            ("Regravar voz", "spatial_tracking", "/revoice", "Trocar a voz de um áudio existente"),
            ("Histórias e elenco", "auto_stories", "/stories", "Diálogos com vários personagens"),
            ("Projetos de narração", "article", "/projects", "Roteiros longos divididos por blocos"),
        ],
    ),
    (
        "VÍDEO & DUBLAGEM",
        [
            ("Dublagem por IA", "movie_filter", "/video-dubbing", "Traduzir, diarizar e dublar vídeos com IA"),
            ("Dublagem humana (ADR)", "record_voice_over", "/video-dubbing-human", "Gravar dublagem com voz humana"),
            ("Editor de vídeo", "video_library", EDITOR_PATH, "Montagem, cortes, legendas e trilha"),
            ("Estúdio YouTube", "smart_display", "/youtube-studio", "Pesquisa, roteiro e produção para YouTube"),
        ],
    ),
    (
        "ÁUDIO & TRANSCRIÇÃO",
        [
            ("Transcrição e legendas", "subtitles", "/transcription", "Transcrever com Whisper e exportar SRT"),
            ("Separar voz e fundo", "spatial_audio_off", "/audio-cleanup", "Isolar voz, música e efeitos com Demucs"),
            ("Ferramentas de áudio", "tune", "/audio-tools", "Volume, ruído, pitch, cortes e formatos"),
        ],
    ),
    (
        "ACERVO & MODELOS",
        [
            ("Minhas vozes", "mic", "/voices", "Referências de voz salvas e favoritas"),
            ("Meus modelos", "inventory_2", "/models", "Checkpoints F5-TTS, Chatterbox e Qwen3-TTS"),
            ("Treinar voz", "model_training", "/training", "Ajuste fino guiado de voz personalizada"),
            ("Músicas de fundo", "library_music", "/music-library", "Trilhas de fundo para dublagem e edição"),
            ("Biblioteca de arquivos", "folder_open", "/files", "Gerenciar uploads e áudios salvos"),
            ("Histórico", "history", "/history", "Todas as gerações recentes"),
        ],
    ),
]

# Maps legacy section titles passed by existing sub-pages to V2 display titles & groups
SECTION_ALIASES_V2 = {
    "Painel inicial": ("INÍCIO", "Painel inicial"),
    "Criar áudio": ("VOZ & ROTEIRO", "Criar áudio"),
    "Regravar áudio": ("VOZ & ROTEIRO", "Regravar voz"),
    "Regravar com outra voz": ("VOZ & ROTEIRO", "Regravar voz"),
    "Histórias e personagens": ("VOZ & ROTEIRO", "Histórias e elenco"),
    "Projetos de narração": ("VOZ & ROTEIRO", "Projetos de narração"),
    "Dublagem por IA": ("VÍDEO & DUBLAGEM", "Dublagem por IA"),
    "Dublagem de vídeo": ("VÍDEO & DUBLAGEM", "Dublagem por IA"),
    "Dublagem convencional com humanos": ("VÍDEO & DUBLAGEM", "Dublagem humana (ADR)"),
    "Editor de vídeo avançado": ("VÍDEO & DUBLAGEM", "Editor de vídeo"),
    "Estúdio YouTube": ("VÍDEO & DUBLAGEM", "Estúdio YouTube"),
    "Transcrição e legendas": ("ÁUDIO & TRANSCRIÇÃO", "Transcrição e legendas"),
    "Limpar áudio do vídeo": ("ÁUDIO & TRANSCRIÇÃO", "Separar voz e fundo"),
    "Ferramentas de áudio": ("ÁUDIO & TRANSCRIÇÃO", "Ferramentas de áudio"),
    "Minhas vozes": ("ACERVO & MODELOS", "Minhas vozes"),
    "Meus modelos": ("ACERVO & MODELOS", "Meus modelos"),
    "Treinar uma voz": ("ACERVO & MODELOS", "Treinar voz"),
    "Músicas de fundo": ("ACERVO & MODELOS", "Músicas de fundo"),
    "Biblioteca de áudios": ("ACERVO & MODELOS", "Biblioteca de arquivos"),
    "Histórico": ("ACERVO & MODELOS", "Histórico"),
    "Configurações": ("SISTEMA", "Configurações"),
}


def make_shell_v2(service, *, classic_port=None):
    t = service.translate_ui
    hardware = service.hardware()
    gpu_summary = (
        f"{hardware['name'].replace('NVIDIA GeForce ', '')} · {hardware['memory']} GB"
        if hardware.get("cuda")
        else "CPU Local"
    )
    all_routes = [
        (group, title, icon, route, desc) for group, items in NAV_GROUPS_V2 for title, icon, route, desc in items
    ] + [("SISTEMA", "Configurações", "settings", "/settings", "GPU, etapas, pronúncia, cache offline e TensorRT")]

    def shell(section, *, local_navigation=None):
        ui.context.client.page.language = service.interface_language()
        ui.colors(primary="#14b8a6", secondary="#334155", accent="#2dd4bf")
        ui.add_head_html(HEAD_HTML_V2)
        ui.add_css(CSS_V2)
        ui.add_body_html(
            "<script>if(window.__f5v2ApplyTheme){window.__f5v2ApplyTheme(document.documentElement.dataset.v2Theme||'dark');}</script>"
        )

        group_label, active_title = SECTION_ALIASES_V2.get(section, ("ESTÚDIO", section))

        def navigate(target):
            if local_navigation and target in local_navigation:
                return local_navigation[target]()
            return ui.navigate.to(target)

        # Command Palette Dialog (Ctrl+K)
        with ui.dialog() as palette, ui.card().classes("v2-palette-card gap-3"):
            with ui.row().classes("w-full items-center gap-2"):
                ui.icon("search", size="20px").classes("text-teal-400")
                query = (
                    ui.input(placeholder=t("Ir para ferramenta, tela ou recurso…"))
                    .props("borderless dense autofocus")
                    .classes("flex-1 text-base")
                )
                ui.label("ESC").classes("v2-kbd")
            ui.separator()
            results_box = ui.column().classes("w-full gap-1 max-h-80 overflow-y-auto")

            def render_palette():
                q = (query.value or "").strip().lower()
                results_box.clear()
                matched = [
                    item
                    for item in all_routes
                    if not q
                    or q in item[1].lower()
                    or q in t(item[1]).lower()
                    or q in item[0].lower()
                    or q in t(item[0]).lower()
                    or q in item[4].lower()
                    or q in t(item[4]).lower()
                ]
                with results_box:
                    if not matched:
                        ui.label(t("Nenhuma tela encontrada.")).classes("studio-muted text-sm p-3")
                    for grp, title, icon, route, desc in matched[:10]:

                        def go(target=route):
                            palette.close()
                            navigate(target)

                        with ui.button(on_click=go).props("flat no-caps").classes("v2-palette-item"):
                            with ui.row().classes("w-full items-center gap-3 text-left"):
                                ui.icon(icon, size="20px").classes("text-teal-400")
                                with ui.column().classes("gap-0 flex-1"):
                                    ui.label(t(title)).classes("text-sm font-semibold leading-tight")
                                    ui.label(t(desc)).classes("text-xs studio-muted leading-tight")
                                ui.label(t(grp)).classes("text-[10px] font-semibold tracking-wider studio-muted")

            query.on_value_change(lambda _: render_palette())
            render_palette()

        def open_palette():
            query.set_value("")
            render_palette()
            palette.open()

        ui.keyboard(on_key=lambda e: open_palette() if e.action.keydown and e.modifiers.ctrl and e.key == "k" else None)

        # Sidebar Navigation — Adaptive Studio Rail
        def render_nav_item(title, icon, route, is_active):
            with (
                ui.row()
                .classes("v2-nav-item flex-nowrap" + (" v2-nav-active" if is_active else ""))
                .on("click", lambda target=route: navigate(target))
            ):
                with ui.element("div").classes("v2-nav-ico"):
                    ui.icon(icon, size="16px")
                ui.label(t(title)).classes("truncate flex-1 leading-tight")
                if is_active:
                    ui.element("span").classes("v2-nav-dot")

        with ui.left_drawer(value=True).props("show-if-above width=256").classes("v2-drawer") as drawer:
            # Minimalist Brand Header
            with ui.row().classes("v2-brand w-full flex-nowrap").on("click", lambda: navigate("/")):
                with ui.row().classes("items-center gap-2.5 flex-nowrap min-w-0"):
                    with ui.element("div").classes("v2-brand-mark"):
                        ui.icon("graphic_eq", size="20px")
                    with ui.column().classes("gap-0 min-w-0"):
                        ui.label("F5 Studio").classes("v2-brand-title truncate")
                        ui.label(t("Workstation de voz, dublagem e vídeo")).classes("v2-brand-sub truncate")
                ui.label("PRO").classes("v2-version-pill shrink-0")

            # Scrollable Navigation Rail
            with ui.column().classes("v2-nav-scroll w-full gap-0"):
                for grp_idx, (grp_name, items) in enumerate(NAV_GROUPS_V2):
                    if grp_idx == 0:
                        # Top home item sits cleanly without a redundant group header
                        for title, icon, route, _desc in items:
                            render_nav_item(title, icon, route, title == active_title)
                        ui.element("div").classes("v2-nav-divider")
                    else:
                        ui.label(t(grp_name)).classes("v2-nav-group")
                        for title, icon, route, _desc in items:
                            render_nav_item(title, icon, route, title == active_title)

            # Pinned Footer: Settings + Adaptive GPU Live Card
            with ui.column().classes("v2-sidebar-footer w-full gap-2"):
                render_nav_item("Configurações", "settings", "/settings", active_title == "Configurações")
                with ui.row().classes("v2-gpu-pill w-full items-center justify-between gap-2 flex-nowrap"):
                    with ui.row().classes("items-center gap-2 min-w-0 flex-nowrap"):
                        ui.element("span").classes("v2-live-dot")
                        ui.label(gpu_summary).classes("v2-gpu-text truncate")
                    ui.label(t("LOCAL")).classes("text-[9px] font-bold tracking-widest text-teal-400 shrink-0")

        # Glassmorphic Top Header
        with ui.header().classes("v2-header px-4 py-2 items-center gap-2 md:gap-3"):
            ui.button(icon="menu", on_click=drawer.toggle).props("flat round dense")
            with ui.row().classes("items-center gap-1.5 text-sm"):
                ui.label(t(group_label)).classes("text-xs font-semibold tracking-wider studio-muted hidden sm:inline")
                ui.icon("chevron_right", size="16px").classes("studio-muted hidden sm:inline")
                ui.label(t(active_title)).classes("font-bold text-sm md:text-base")
            ui.space()

            with ui.button(on_click=open_palette).props("flat no-caps").classes("v2-search-trigger hidden sm:flex"):
                with ui.row().classes("items-center gap-3"):
                    with ui.row().classes("items-center gap-1.5"):
                        ui.icon("search", size="16px")
                        ui.label(t("Ir para…")).classes("text-xs")
                    ui.label("Ctrl K").classes("v2-kbd")

            async def toggle_theme():
                await ui.run_javascript("window.__f5v2ToggleTheme()")

            ui.button(icon="contrast", on_click=toggle_theme).props("flat round dense").tooltip(
                t("Alternar tema Escuro Pro / Claro Editorial")
            )

            async def change_language(event):
                if event.value != service.interface_language():
                    service.set_interface_language(event.value)
                    ui.navigate.reload()

            with ui.row().classes("items-center gap-1"):
                ui.icon("translate", size="18px").classes("text-teal-400 hidden sm:inline")
                ui.select(
                    INTERFACE_LANGUAGES,
                    value=service.interface_language(),
                    label=t("Idioma da interface"),
                    on_change=change_language,
                ).props("outlined dense").style("width:175px;max-width:44vw")

            if classic_port is not None:
                ui.button(
                    f"{t('Clássico')} :{classic_port}",
                    icon="open_in_new",
                    on_click=lambda: ui.navigate.to(f"http://127.0.0.1:{classic_port}", new_tab=True),
                ).props("flat no-caps dense").classes("v2-classic-pill")

        return ui.column().classes("w-full max-w-6xl mx-auto p-4 md:p-7 gap-5")

    return shell


def register_v2_custom_pages(service, shell, action, audio_upload):
    t = service.translate_ui

    @ui.page("/")
    @ui.page("/hub")
    def hub_page():
        data = service.read()
        hardware = service.hardware()
        voices = data.get("voices", [])
        models = service.models()
        settings = data.get("settings", {})
        prefs = load_director_prefs(service)
        statuses = provider_status(service)

        # Auto-pick an active provider if current one isn't ready
        active_provider = prefs["provider"]
        if not statuses.get(active_provider, {}).get("ready"):
            for candidate in ("ollama", "gemini", "openai", "anthropic"):
                if statuses[candidate]["ready"]:
                    active_provider = candidate
                    break

        active_model = prefs["models"].get(active_provider, "")
        if active_provider == "ollama" and statuses["ollama"]["models"]:
            if active_model not in statuses["ollama"]["models"]:
                active_model = statuses["ollama"]["models"][0]
        elif active_provider != "ollama" and not active_model:
            active_model = MODEL_PRESETS[active_provider][0]

        voice_options = {v["id"]: v["name"] for v in voices}
        default_voice = next(iter(voice_options), None)
        model_choices = service.model_choices()
        default_tts_model = next(
            (mid for mid, label in model_choices.items() if "portugu" in label.lower()),
            next(iter(model_choices), "original"),
        )

        console_state = {
            "mode": "assistant",
            "provider": active_provider,
            "model": active_model,
            "busy": False,
            "messages": [],  # list of dicts: {role, text, provider, model, action, audio_path}
        }

        with shell("Painel inicial"):
            # ===== Easy 1-Click AI Configuration Modal (Ollama / Gemini / GPT / Claude) =====
            with ui.dialog() as ai_config_dlg, ui.card().classes("studio-card w-full max-w-2xl gap-4"):
                with ui.row().classes("w-full items-center justify-between"):
                    with ui.row().classes("items-center gap-2.5"):
                        with ui.element("div").classes("v2-icon-box"):
                            ui.icon("psychology", size="22px")
                        with ui.column().classes("gap-0"):
                            ui.label(t("Configurar cérebro de IA")).classes("text-lg font-bold")
                            ui.label(
                                t("Escolha IA local (Ollama) ou conecte Gemini, OpenAI (GPT) ou Claude em segundos.")
                            ).classes("studio-muted text-xs")
                    ui.button(icon="close", on_click=ai_config_dlg.close).props("flat round dense")

                with ui.tabs().classes("w-full").props("align=left dense no-caps indicator-color=teal-4") as cfg_tabs:
                    tab_ol = ui.tab("ollama", label="Ollama (Local)", icon="computer")
                    tab_gm = ui.tab("gemini", label="Gemini", icon="auto_awesome")
                    tab_oa = ui.tab("openai", label="OpenAI (GPT)", icon="bolt")
                    tab_an = ui.tab("anthropic", label="Claude", icon="smart_toy")

                cfg_status_label = ui.label("").classes("text-xs font-mono text-teal-400")

                with ui.tab_panels(cfg_tabs, value=console_state["provider"]).classes("w-full bg-transparent"):
                    # --- Ollama Local ---
                    with ui.tab_panel(tab_ol).classes("p-0 pt-3 gap-3"):
                        with ui.column().classes("w-full gap-3"):
                            ol_models = statuses["ollama"]["models"]
                            ol_badge = ui.label(
                                f"Ollama · {len(ol_models)} {t('modelo(s) local(is)')}"
                                if ol_models
                                else t("Ollama não encontrado em http://127.0.0.1:11434 (ou sem modelos baixados).")
                            ).classes("text-xs font-mono " + ("text-teal-400" if ol_models else "text-amber-400"))
                            ol_select = ui.select(
                                ol_models,
                                value=prefs["models"].get("ollama")
                                if prefs["models"].get("ollama") in ol_models
                                else (ol_models[0] if ol_models else None),
                                label=t("Modelo instalado no Ollama"),
                            ).props("outlined dense")

                            async def refresh_ollama():
                                found = await run.io_bound(lambda: list_ollama_models(force=True))
                                ol_select.set_options(found, value=found[0] if found else None)
                                ol_badge.set_text(
                                    f"Ollama · {len(found)} {t('modelo(s) local(is)')}"
                                    if found
                                    else t("Ollama não encontrado em http://127.0.0.1:11434 (ou sem modelos baixados).")
                                )
                                ui.notify(f"{len(found)} {t('modelo(s) local(is)')}", type="info")

                            async def activate_ollama():
                                chosen = ol_select.value or ""
                                save_director_prefs(service, "ollama", chosen)
                                console_state["provider"] = "ollama"
                                console_state["model"] = chosen
                                sync_console_provider_ui()
                                ai_config_dlg.close()
                                ui.notify(f"Ollama · {chosen or 'local'} — {t('Ativado!')}", type="positive")

                            async def test_ollama():
                                cfg_status_label.set_text(t("Testando conexão…"))
                                res = await action(test_provider_connection, service, "ollama", ol_select.value or "")
                                cfg_status_label.set_text(res or "")

                            with ui.row().classes("w-full justify-between flex-wrap gap-2 pt-1"):
                                with ui.row().classes("gap-2"):
                                    ui.button(t("Atualizar modelos"), icon="refresh", on_click=refresh_ollama).props(
                                        "flat no-caps"
                                    )
                                    ui.button(t("Testar conexão"), icon="lan", on_click=test_ollama).props(
                                        "outline no-caps"
                                    )
                                ui.button(t("Usar IA Local"), icon="check", on_click=activate_ollama).props(
                                    "unelevated no-caps"
                                )

                    # --- Cloud Providers (Gemini / OpenAI / Anthropic) ---
                    for prov_key, tab_ref, placeholder_key in (
                        ("gemini", tab_gm, "AIzaSy…"),
                        ("openai", tab_oa, "sk-proj-…"),
                        ("anthropic", tab_an, "sk-ant-…"),
                    ):
                        with ui.tab_panel(tab_ref).classes("p-0 pt-3"):
                            with ui.column().classes("w-full gap-3"):
                                has_key = service.review_key_active(prov_key)
                                status_txt = ui.label(
                                    t("Chave de API salva neste Studio.")
                                    if has_key
                                    else t("Nenhuma chave salva ainda para este provedor.")
                                ).classes("text-xs font-mono " + ("text-teal-400" if has_key else "studio-muted"))

                                key_in = ui.input(
                                    label=f"API Key ({PROVIDER_LABELS[prov_key]})",
                                    placeholder=placeholder_key,
                                    password=True,
                                    password_toggle_button=True,
                                ).props("outlined dense autocomplete=off")
                                model_in = ui.select(
                                    MODEL_PRESETS[prov_key],
                                    value=prefs["models"].get(prov_key) or MODEL_PRESETS[prov_key][0],
                                    label=t("Modelo"),
                                    with_input=True,
                                    new_value_mode="add-unique",
                                ).props("outlined dense")
                                ui.link(
                                    t("Abrir página para gerar sua chave de API"),
                                    API_KEY_URLS[prov_key],
                                    new_tab=True,
                                ).classes("text-xs")

                                async def save_cloud(p=prov_key, ki=key_in, mi=model_in, st=status_txt):
                                    raw_k = (ki.value or "").strip()
                                    if raw_k:
                                        ok = await action(service.save_review_key, p, raw_k)
                                        if ok is None and not service.review_key_active(p):
                                            return
                                        ki.set_value("")
                                    elif not service.review_key_active(p):
                                        ui.notify(t("Informe a chave da API do provedor escolhido."), type="warning")
                                        return
                                    chosen_m = (mi.value or MODEL_PRESETS[p][0]).strip()
                                    save_director_prefs(service, p, chosen_m)
                                    console_state["provider"] = p
                                    console_state["model"] = chosen_m
                                    st.set_text(t("Chave de API salva neste Studio."))
                                    sync_console_provider_ui()
                                    ai_config_dlg.close()
                                    ui.notify(f"{PROVIDER_LABELS[p]} ({chosen_m}) — {t('Ativado!')}", type="positive")

                                async def test_cloud(p=prov_key, ki=key_in, mi=model_in):
                                    cfg_status_label.set_text(t("Testando conexão…"))
                                    res = await action(
                                        test_provider_connection, service, p, mi.value or "", (ki.value or "").strip()
                                    )
                                    cfg_status_label.set_text(res or "")

                                async def remove_cloud(p=prov_key, st=status_txt):
                                    await run.io_bound(clear_review_key, service, p)
                                    st.set_text(t("Nenhuma chave salva ainda para este provedor."))
                                    sync_console_provider_ui()
                                    ui.notify(f"{PROVIDER_LABELS[p]} — {t('Chave removida.')}", type="info")

                                with ui.row().classes("w-full justify-between flex-wrap gap-2 pt-1"):
                                    with ui.row().classes("gap-2"):
                                        ui.button(t("Testar conexão"), icon="lan", on_click=test_cloud).props(
                                            "outline no-caps"
                                        )
                                        ui.button(
                                            t("Remover chave"), icon="delete_outline", on_click=remove_cloud
                                        ).props("flat no-caps color=red-4")
                                    ui.button(t("Salvar e ativar"), icon="check", on_click=save_cloud).props(
                                        "unelevated no-caps"
                                    )

            # ===== HERO STAGE & CENTRAL AI OMNI-CONSOLE =====
            player_state = {
                "path": "",
                "title": "",
                "subtitle": "",
                "orb_seed": "studio",
                "autoplay": False,
                "visible": False,
            }

            with ui.column().classes("v2-hero-stage w-full items-center gap-5 v2-fade-up"):
                ui.element("div").classes("v2-aurora-orb v2-aurora-1")
                ui.element("div").classes("v2-aurora-orb v2-aurora-2")
                ui.element("div").classes("v2-aurora-orb v2-aurora-3")

                # Editorial Greeting + Hardware Pill
                with ui.column().classes("items-center text-center gap-2 z-10 max-w-3xl"):
                    with ui.row().classes("items-center gap-2 justify-center flex-wrap"):
                        with ui.row().classes("v2-greeting-pill"):
                            ui.element("span").classes("v2-status-dot v2-status-ready")
                            ui.label(t(_time_greeting())).classes("font-semibold")
                            ui.label("·").classes("opacity-40")
                            gpu_short = (
                                f"{hardware['name'].replace('NVIDIA GeForce ', '')} · {hardware['memory']} GB"
                                if hardware.get("cuda")
                                else t("Modo CPU")
                            )
                            ui.label(gpu_short).classes("font-mono text-[11px]")
                            ui.label("·").classes("opacity-40")
                            ui.label(f"{settings.get('steps', 32)} {t('etapas')}").classes(
                                "font-mono text-[11px] text-teal-400"
                            )
                    ui.label(t("O que vamos criar hoje?")).classes("v2-shimmer-title")
                    ui.label(
                        t("Fale instantaneamente com suas vozes ou comande sua IA local e na nuvem no mesmo estúdio.")
                    ).classes("studio-muted text-sm md:text-base max-w-xl")

                # Central Glowing Omni-Console (AI Director + Instant Speech)
                with ui.element("div").classes("v2-omni-wrap z-10"):
                    with ui.column().classes("v2-omni-inner gap-3"):
                        # Top Mode Selector Pills
                        mode_buttons = {}
                        modes_meta = [
                            ("tts", t("Fala instantânea"), "record_voice_over"),
                            ("assistant", t("Assistente IA"), "auto_awesome"),
                            ("audio", t("Criar Voz com IA"), "graphic_eq"),
                            ("script", t("Roteiro & História"), "auto_stories"),
                            ("dubbing", t("Direção de Dublagem"), "movie_filter"),
                        ]

                        def select_mode(new_mode):
                            console_state["mode"] = new_mode
                            for key, btn in mode_buttons.items():
                                btn.classes(
                                    add="v2-mode-pill-active" if key == new_mode else "",
                                    remove="" if key == new_mode else "v2-mode-pill-active",
                                )
                            polish_btn.set_visibility(new_mode == "tts")
                            if new_mode == "tts":
                                send_btn.set_text(t("Gerar fala"))
                                send_btn.props("icon=graphic_eq")
                            else:
                                send_btn.set_text(t("Criar / Enviar"))
                                send_btn.props("icon=arrow_upward")
                            placeholders = {
                                "tts": t(
                                    "Digite ou cole o texto para narrar imediatamente na GPU com a voz selecionada…"
                                ),
                                "assistant": t(
                                    "Peça para abrir qualquer tela, criar roteiro, gerar áudio ou ajustar configurações…"
                                ),
                                "audio": t(
                                    "Descreva a fala ou ideia — a IA escreve o texto natural e já gera o áudio com a voz escolhida…"
                                ),
                                "script": t("Descreva o tema, duração e tom do roteiro ou diálogo com personagens…"),
                                "dubbing": t("Cole falas para adaptar tradução, emoção ou sincronia para dublagem…"),
                            }
                            prompt_input.props(f"placeholder={json.dumps(placeholders[new_mode], ensure_ascii=False)}")

                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                            with ui.row().classes("items-center gap-1 flex-wrap"):
                                for m_key, m_label, m_icon in modes_meta:
                                    btn = (
                                        ui.button(m_label, icon=m_icon, on_click=lambda k=m_key: select_mode(k))
                                        .props("flat dense no-caps")
                                        .classes(
                                            "v2-mode-pill" + (" v2-mode-pill-active" if m_key == "assistant" else "")
                                        )
                                    )
                                    mode_buttons[m_key] = btn

                            with ui.row().classes("items-center gap-1.5"):
                                status_dot = ui.element("span").classes("v2-status-dot v2-status-ready")
                                active_ai_label = ui.label("").classes("text-[11px] font-mono studio-muted")

                        # Central Prompt / Speech Textarea + Live Char Counter
                        prompt_input = (
                            ui.textarea(
                                placeholder=t(
                                    "Peça para abrir qualquer tela, criar roteiro, gerar áudio ou ajustar configurações…"
                                )
                            )
                            .props("borderless autogrow rows=2")
                            .classes("w-full text-base px-1")
                        )

                        # Always-accessible Voice Orb & TTS Engine Strip
                        with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                            console_voice_orb = (
                                ui.element("div")
                                .classes("v2-voice-orb v2-voice-orb-sm")
                                .style(_voice_orb_style(voice_options.get(default_voice, "studio")))
                            )
                            tts_voice_sel = (
                                ui.select(
                                    voice_options or {"": t("Nenhuma voz salva (cadastre em Minhas vozes)")},
                                    value=default_voice or "",
                                    label=t("Voz ativa"),
                                )
                                .props("outlined dense")
                                .style("min-width:175px;flex:1 1 175px")
                            )
                            tts_model_sel = (
                                ui.select(
                                    model_choices,
                                    value=default_tts_model,
                                    label=t("Modelo de voz"),
                                )
                                .props("outlined dense")
                                .style("min-width:195px;flex:1 1 195px")
                            )
                            char_counter = ui.label(f"0 {t('caracteres')}").classes(
                                "text-[11px] font-mono studio-muted ml-auto"
                            )

                        def _update_console_voice_orb(e=None):
                            vname = voice_options.get(tts_voice_sel.value, "studio")
                            console_voice_orb.style(_voice_orb_style(vname))

                        tts_voice_sel.on_value_change(_update_console_voice_orb)
                        prompt_input.on_value_change(
                            lambda e: char_counter.set_text(f"{len((e.value or '').strip())} {t('caracteres')}")
                        )

                        ui.separator()

                        # Bottom Control Dock (AI Brain + Easy Config + Instant Actions)
                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                            with ui.row().classes("items-center gap-2 flex-wrap"):
                                prov_select = (
                                    ui.select(
                                        PROVIDER_LABELS,
                                        value=console_state["provider"],
                                    )
                                    .props("outlined dense")
                                    .style("width:168px")
                                )
                                model_select = (
                                    ui.select(
                                        statuses[console_state["provider"]]["models"] or [console_state["model"] or ""],
                                        value=console_state["model"],
                                        with_input=True,
                                        new_value_mode="add-unique",
                                    )
                                    .props("outlined dense")
                                    .style("width:185px")
                                )
                                ui.button(
                                    t("Configurar IA"),
                                    icon="key",
                                    on_click=lambda: (
                                        cfg_tabs.set_value(console_state["provider"]),
                                        ai_config_dlg.open(),
                                    ),
                                ).props("flat dense no-caps size=sm")

                            with ui.row().classes("items-center gap-2"):
                                thinking_row = ui.row().classes("items-center gap-2")
                                thinking_row.set_visibility(False)
                                with thinking_row:
                                    with ui.element("div").classes("v2-eq"):
                                        for _ in range(5):
                                            ui.element("span")
                                    thinking_label = ui.label(t("Pensando…")).classes("text-xs font-mono text-teal-400")

                                polish_btn = ui.button(t("Melhorar com IA"), icon="auto_fix_high").props(
                                    "outline dense no-caps"
                                )
                                polish_btn.set_visibility(False)

                                send_btn = (
                                    ui.button(t("Criar / Enviar"), icon="arrow_upward")
                                    .props("unelevated no-caps")
                                    .classes("v2-send-btn")
                                    .tooltip("Ctrl+Enter")
                                )

                        def sync_console_provider_ui():
                            st_map = provider_status(service)
                            p = console_state["provider"]
                            ready = st_map[p]["ready"]
                            models_avail = st_map[p]["models"]
                            if p == "ollama" and models_avail and console_state["model"] not in models_avail:
                                console_state["model"] = models_avail[0]
                            elif p != "ollama" and not console_state["model"]:
                                console_state["model"] = MODEL_PRESETS[p][0]
                            prov_select.set_value(p)
                            opts = list(models_avail)
                            if console_state["model"] and console_state["model"] not in opts:
                                opts.insert(0, console_state["model"])
                            model_select.set_options(opts or [""], value=console_state["model"])
                            status_dot.classes(
                                add="v2-status-ready" if ready else "v2-status-warn",
                                remove="v2-status-warn" if ready else "v2-status-ready",
                            )
                            active_ai_label.set_text(
                                f"{PROVIDER_LABELS[p]} · {console_state['model'] or t('configurar')}"
                            )

                        def on_provider_change(e):
                            if e.value and e.value != console_state["provider"]:
                                console_state["provider"] = e.value
                                saved_m = load_director_prefs(service)["models"].get(e.value, "")
                                console_state["model"] = saved_m
                                sync_console_provider_ui()
                                save_director_prefs(service, console_state["provider"], console_state["model"])

                        def on_model_change(e):
                            if e.value is not None:
                                console_state["model"] = str(e.value)
                                save_director_prefs(service, console_state["provider"], console_state["model"])
                                active_ai_label.set_text(
                                    f"{PROVIDER_LABELS[console_state['provider']]} · {console_state['model']}"
                                )

                        prov_select.on_value_change(on_provider_change)
                        model_select.on_value_change(on_model_change)
                        sync_console_provider_ui()

                # Quick Suggestion Chips (blend of Instant Speech + AI Director)
                suggestions = [
                    ("record_voice_over", t("Olá! Bem-vindo ao nosso estúdio de voz com qualidade de cinema."), "tts"),
                    ("auto_awesome", t("Escreva uma abertura épica de 15s para vídeo"), "audio"),
                    ("auto_stories", t("Crie um diálogo curto entre 2 personagens"), "script"),
                    ("movie_filter", t("Abrir Dublagem por IA"), "assistant"),
                ]
                with ui.row().classes("items-center justify-center flex-wrap gap-2 z-10 max-w-3xl"):
                    for s_icon, s_text, s_mode in suggestions:

                        def apply_suggestion(txt=s_text, md=s_mode):
                            select_mode(md)
                            prompt_input.set_value(txt)

                        ui.button(s_text, icon=s_icon, on_click=apply_suggestion).props("flat dense no-caps").classes(
                            "v2-suggest-chip"
                        )

                # Inline AI Response & Action Feed
                feed_container = ui.column().classes("w-full max-w-[860px] gap-3 z-10")

                def open_in_dock(path, title, subtitle="", orb_seed="studio", autoplay=True):
                    if not path or not Path(path).is_file():
                        ui.notify(t("Arquivo não encontrado"), type="warning")
                        return
                    player_state.update(
                        {
                            "path": str(path),
                            "title": (title or Path(path).name).strip(),
                            "subtitle": subtitle,
                            "orb_seed": orb_seed or title or "studio",
                            "autoplay": autoplay,
                            "visible": True,
                        }
                    )
                    render_player_dock()
                    render_recent_list()
                    render_voices_list()

                async def synthesize_from_console(spoken_text, msg_dict=None):
                    vid = tts_voice_sel.value
                    if not vid:
                        ui.notify(t("Salve uma voz em Minhas vozes para gerar áudio direto daqui."), type="warning")
                        return
                    thinking_label.set_text(t("Gerando áudio na GPU…"))
                    thinking_row.set_visibility(True)
                    send_btn.disable()
                    polish_btn.disable()
                    try:
                        entry = await action(
                            service.generate,
                            spoken_text,
                            voice_id=vid,
                            model_id=tts_model_sel.value or "original",
                        )
                        if entry and entry.get("path"):
                            vname = voice_options.get(vid, "Voz")
                            mname = entry.get("model_name") or model_choices.get(tts_model_sel.value, "F5-TTS")
                            if msg_dict is not None:
                                msg_dict["audio_path"] = entry["path"]
                                msg_dict["audio_model"] = mname
                            else:
                                console_state["messages"].append(
                                    {
                                        "role": "assistant",
                                        "text": spoken_text,
                                        "provider": "tts",
                                        "model": f"{vname} · {mname}",
                                        "audio_path": entry["path"],
                                    }
                                )
                            render_feed()
                            open_in_dock(
                                entry["path"],
                                spoken_text[:95] + ("…" if len(spoken_text) > 95 else ""),
                                subtitle=f"{vname} · {mname}",
                                orb_seed=vname,
                                autoplay=True,
                            )
                            ui.notify(t("Áudio pronto!"), type="positive")
                    finally:
                        thinking_row.set_visibility(False)
                        send_btn.enable()
                        polish_btn.enable()

                async def polish_tts_text():
                    raw_txt = (prompt_input.value or "").strip()
                    if not raw_txt or console_state["busy"]:
                        return
                    console_state["busy"] = True
                    thinking_label.set_text(f"{PROVIDER_LABELS[console_state['provider']]}…")
                    thinking_row.set_visibility(True)
                    send_btn.disable()
                    polish_btn.disable()
                    try:
                        res = await action(
                            ask_director,
                            service,
                            f"Reescreva e pontue este texto para soar natural, expressivo e fluido em voz alta:\n{raw_txt}",
                            mode="audio",
                            provider=console_state["provider"],
                            model=console_state["model"],
                        )
                        if res and res.get("reply"):
                            prompt_input.set_value(res["reply"])
                            ui.notify(t("Texto aprimorado pela IA!"), type="positive")
                    finally:
                        console_state["busy"] = False
                        thinking_row.set_visibility(False)
                        send_btn.enable()
                        polish_btn.enable()

                async def execute_ai_action(act, msg_dict):
                    kind = act.get("type")
                    if kind == "navigate" and act.get("route"):
                        ui.navigate.to(act["route"])
                    elif kind == "generate_audio" and act.get("text"):
                        await synthesize_from_console(act["text"], msg_dict)
                    elif kind == "set_steps" and act.get("steps") in (16, 32, 48):
                        cur = service.read()["settings"]
                        await action(
                            service.settings,
                            cur["device"],
                            int(act["steps"]),
                            cur["speed"],
                            cur.get("precision", "fp16"),
                        )
                        ui.notify(f"Etapas atualizadas para {act['steps']}.", type="positive")
                    elif kind == "set_language" and act.get("locale") in INTERFACE_LANGUAGES:
                        service.set_interface_language(act["locale"])
                        ui.navigate.reload()

                def render_feed():
                    feed_container.clear()
                    if not console_state["messages"]:
                        return
                    with feed_container:
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(t("Resposta da IA")).classes(
                                "text-xs font-bold uppercase tracking-wider studio-muted"
                            )
                            ui.button(
                                t("Limpar"),
                                icon="clear_all",
                                on_click=lambda: (console_state["messages"].clear(), render_feed()),
                            ).props("flat dense no-caps size=xs")
                        for msg in reversed(console_state["messages"][-6:]):
                            if msg["role"] == "user":
                                continue
                            with ui.card().classes("studio-card w-full gap-3 v2-fade-up"):
                                with ui.row().classes("w-full items-center justify-between gap-2"):
                                    with ui.row().classes("items-center gap-2"):
                                        ui.icon(
                                            "graphic_eq" if msg.get("provider") == "tts" else "auto_awesome",
                                            size="18px",
                                        ).classes("text-teal-400")
                                        badge_txt = (
                                            msg.get("model", "F5-TTS")
                                            if msg.get("provider") == "tts"
                                            else f"{PROVIDER_LABELS.get(msg.get('provider', ''), 'IA')} · {msg.get('model', '')}"
                                        )
                                        ui.badge(badge_txt).props("outline color=teal-4")
                                ui.label(msg["text"]).classes("text-sm leading-relaxed whitespace-pre-wrap")

                                with ui.row().classes("w-full items-center gap-2 flex-wrap pt-1"):
                                    if msg.get("audio_path") and Path(msg["audio_path"]).is_file():
                                        ui.button(
                                            t("Ouvir no player"),
                                            icon="play_arrow",
                                            on_click=lambda p=msg["audio_path"],
                                            tx=msg["text"],
                                            md=msg.get("model", ""): open_in_dock(
                                                p, tx[:90], subtitle=md, orb_seed=md, autoplay=True
                                            ),
                                        ).props("unelevated dense no-caps color=teal-5")
                                        ui.button(
                                            t("Baixar WAV"),
                                            icon="download",
                                            on_click=lambda p=msg["audio_path"]: ui.download.file(p),
                                        ).props("flat dense no-caps size=sm")
                                        ui.button(
                                            t("Editor de vídeo"),
                                            icon="video_library",
                                            on_click=lambda p=msg["audio_path"]: send_to_video_editor(
                                                service, action, [(p, Path(p).name)], "Áudio IA"
                                            ),
                                        ).props("flat dense no-caps size=sm")
                                    if msg.get("action") and not msg.get("audio_path"):
                                        act = msg["action"]
                                        ui.button(
                                            act.get("label") or t("Executar ação"),
                                            icon="play_arrow",
                                            on_click=lambda a=act, m=msg: execute_ai_action(a, m),
                                        ).props("unelevated dense no-caps color=teal-5")
                                    if not msg.get("audio_path") and msg["text"].strip():
                                        ui.button(
                                            t("Gerar áudio deste texto"),
                                            icon="graphic_eq",
                                            on_click=lambda tx=msg["text"], m=msg: synthesize_from_console(tx, m),
                                        ).props("outline dense no-caps size=sm")

                async def submit_prompt():
                    user_msg = (prompt_input.value or "").strip()
                    if not user_msg or console_state["busy"]:
                        return
                    if console_state["mode"] == "tts":
                        console_state["busy"] = True
                        try:
                            await synthesize_from_console(user_msg)
                        finally:
                            console_state["busy"] = False
                        return
                    console_state["busy"] = True
                    thinking_label.set_text(f"{PROVIDER_LABELS[console_state['provider']]}…")
                    thinking_row.set_visibility(True)
                    send_btn.disable()
                    polish_btn.disable()
                    try:
                        hist = [(m["role"], m["text"]) for m in console_state["messages"][-6:]]
                        res = await action(
                            ask_director,
                            service,
                            user_msg,
                            mode=console_state["mode"],
                            provider=console_state["provider"],
                            model=console_state["model"],
                            history=hist,
                        )
                        if res:
                            prompt_input.set_value("")
                            console_state["messages"].append({"role": "user", "text": user_msg})
                            ai_entry = {
                                "role": "assistant",
                                "text": res["reply"],
                                "provider": res["provider"],
                                "model": res["model"],
                                "action": res["action"],
                            }
                            console_state["messages"].append(ai_entry)
                            render_feed()
                            if (
                                console_state["mode"] == "audio"
                                and res["action"]
                                and res["action"].get("type") == "generate_audio"
                                and tts_voice_sel.value
                            ):
                                await synthesize_from_console(res["action"]["text"], ai_entry)
                    finally:
                        console_state["busy"] = False
                        thinking_row.set_visibility(False)
                        send_btn.enable()
                        polish_btn.enable()

                send_btn.on_click(submit_prompt)
                polish_btn.on_click(polish_tts_text)
                prompt_input.on("keydown.ctrl.enter", submit_prompt)

            # ===== QUICK-CREATE ACTION STRIP (6 Tactile Tiles) =====
            quick_tiles = [
                ("Texto para Fala", "graphic_eq", "/create", "v2-tone-teal"),
                ("Minhas vozes", "mic", "/voices", "v2-tone-violet"),
                ("Dublagem por IA", "movie_filter", "/video-dubbing", "v2-tone-sky"),
                ("Editor de vídeo", "video_library", EDITOR_PATH, "v2-tone-rose"),
                ("Histórias e elenco", "auto_stories", "/stories", "v2-tone-amber"),
                ("Transcrição", "subtitles", "/transcription", "v2-tone-emerald"),
            ]
            with ui.element("div").classes("w-full grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3"):
                for idx, (label, icon, route, tone) in enumerate(quick_tiles):
                    with (
                        ui.column()
                        .classes("v2-quick-tile v2-fade-up")
                        .style(f"animation-delay:{idx * 45}ms")
                        .on("click", lambda r=route: ui.navigate.to(r))
                    ):
                        with ui.element("div").classes(f"v2-tile-icon {tone}"):
                            ui.icon(icon, size="22px")
                        ui.label(t(label)).classes("text-xs font-semibold leading-tight")

            # ===== 2-COLUMN WORKSPACE: RECENT TIMELINE + VOICE LIBRARY & MODELS =====
            with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-12 gap-4 pt-1"):
                # Left: Compact Recent Generations Timeline (click Play -> Sticky Bottom Dock)
                with ui.card().classes("studio-card lg:col-span-7 gap-3"):
                    with ui.row().classes("w-full items-center justify-between"):
                        with ui.row().classes("items-center gap-2"):
                            ui.icon("history", size="20px").classes("text-teal-400")
                            ui.label(t("Últimas gerações")).classes("font-bold text-base")
                        ui.button(
                            t("Ver histórico completo"),
                            icon="arrow_forward",
                            on_click=lambda: ui.navigate.to("/history"),
                        ).props("flat dense no-caps size=sm")

                    recent_box = ui.column().classes("w-full gap-2")

                    def render_recent_list():
                        recent_box.clear()
                        latest_history = service.read().get("history", [])
                        with recent_box:
                            if not latest_history:
                                ui.label(t("Nenhum áudio gerado ainda. Clique em Criar áudio para começar.")).classes(
                                    "studio-muted text-sm py-4"
                                )
                                return
                            for entry in latest_history[:6]:
                                ep = entry.get("path") or ""
                                exists = bool(ep and Path(ep).is_file())
                                is_playing = player_state["visible"] and player_state["path"] == ep
                                snippet = (entry.get("text") or "").strip() or Path(ep).name
                                model_label = entry.get("model_name") or (
                                    Path(entry["checkpoint"]).name if entry.get("checkpoint") else "F5-TTS"
                                )
                                with ui.row().classes(
                                    "v2-recent-row w-full items-center gap-3 flex-nowrap"
                                    + (" v2-row-playing" if is_playing else "")
                                ):
                                    ui.button(
                                        icon="equalizer" if is_playing else "play_arrow",
                                        on_click=lambda p=ep, s=snippet, ml=model_label: open_in_dock(
                                            p,
                                            s[:95] + ("…" if len(s) > 95 else ""),
                                            subtitle=ml,
                                            orb_seed=ml + s[:16],
                                            autoplay=True,
                                        ),
                                    ).props("flat round dense").classes("v2-play-btn").set_enabled(exists)

                                    with ui.column().classes("gap-0.5 flex-1 min-w-0"):
                                        ui.label(snippet[:95] + ("…" if len(snippet) > 95 else "")).classes(
                                            "text-sm font-medium truncate w-full"
                                        )
                                        with ui.row().classes("items-center gap-2"):
                                            ui.label(model_label).classes("text-[11px] font-mono text-teal-400")
                                            if entry.get("created_at"):
                                                ui.label(str(entry["created_at"])[:16].replace("T", " ")).classes(
                                                    "text-[11px] studio-muted font-mono"
                                                )

                                    if exists:
                                        with ui.row().classes("items-center gap-0.5 shrink-0"):
                                            ui.button(
                                                icon="download",
                                                on_click=lambda p=ep: ui.download.file(p),
                                            ).props("flat round dense size=sm").tooltip(t("Baixar áudio"))
                                            ui.button(
                                                icon="video_library",
                                                on_click=lambda p=ep: send_to_video_editor(
                                                    service, action, [(p, Path(p).name)], "Áudio"
                                                ),
                                            ).props("flat round dense size=sm").tooltip(t("Editor de vídeo"))

                    render_recent_list()

                # Right: Voice Library Showcase (Orb Avatars + Preview + Use) + Engines
                with ui.column().classes("lg:col-span-5 gap-4"):
                    with ui.card().classes("studio-card w-full gap-3"):
                        with ui.row().classes("w-full items-center justify-between"):
                            with ui.row().classes("items-center gap-2"):
                                ui.icon("spatial_audio", size="20px").classes("text-teal-400")
                                ui.label(f"{t('Biblioteca de vozes')} ({len(voices)})").classes("font-bold text-base")
                            ui.button(t("Nova voz"), icon="add", on_click=lambda: ui.navigate.to("/voices")).props(
                                "flat dense no-caps size=sm"
                            )

                        voices_box = ui.column().classes("w-full gap-2")

                        def use_voice_in_console(voice_dict):
                            tts_voice_sel.set_value(voice_dict["id"])
                            _update_console_voice_orb()
                            select_mode("tts")
                            ui.notify(f"{voice_dict['name']} — {t('Voz selecionada no console!')}", type="positive")

                        def render_voices_list():
                            voices_box.clear()
                            with voices_box:
                                if not voices:
                                    ui.label(t("Adicione sua primeira voz em Minhas vozes.")).classes(
                                        "text-xs studio-muted py-2"
                                    )
                                    return
                                for v in voices[:5]:
                                    ref_p = v.get("reference") or ""
                                    ref_ok = bool(ref_p and Path(ref_p).is_file())
                                    is_playing = player_state["visible"] and player_state["path"] == ref_p
                                    with ui.row().classes(
                                        "v2-voice-row w-full items-center gap-2.5 flex-nowrap"
                                        + (" v2-row-playing" if is_playing else "")
                                    ):
                                        ui.element("div").classes("v2-voice-orb v2-voice-orb-md").style(
                                            _voice_orb_style(v["name"])
                                        )
                                        with ui.column().classes("gap-0 flex-1 min-w-0"):
                                            ui.label(v["name"]).classes("text-sm font-semibold truncate w-full")
                                            tx = (v.get("transcript") or t("Voz de referência salva")).strip()
                                            ui.label(tx[:46] + ("…" if len(tx) > 46 else "")).classes(
                                                "text-[11px] studio-muted truncate w-full"
                                            )
                                        with ui.row().classes("items-center gap-1 shrink-0"):
                                            if ref_ok:
                                                ui.button(
                                                    icon="equalizer" if is_playing else "play_arrow",
                                                    on_click=lambda p=ref_p, vn=v["name"]: open_in_dock(
                                                        p,
                                                        vn,
                                                        subtitle=t("Amostra de voz de referência"),
                                                        orb_seed=vn,
                                                        autoplay=True,
                                                    ),
                                                ).props("flat round dense size=sm").classes("v2-play-btn").tooltip(
                                                    t("Ouvir amostra")
                                                )
                                            ui.button(
                                                t("Usar"),
                                                on_click=lambda vd=v: use_voice_in_console(vd),
                                            ).props("outline dense no-caps size=sm")

                        render_voices_list()

                    # Compact Engines & Models Overview
                    with ui.card().classes("studio-card w-full gap-2.5"):
                        with ui.row().classes("w-full items-center justify-between"):
                            with ui.row().classes("items-center gap-2"):
                                ui.icon("inventory_2", size="18px").classes("text-teal-400")
                                ui.label(f"{t('Modelos prontos')} ({len(models)})").classes("font-bold text-sm")
                            with ui.row().classes("gap-1"):
                                ui.button(t("Treinar"), on_click=lambda: ui.navigate.to("/training")).props(
                                    "flat dense no-caps size=xs"
                                )
                                ui.button(t("Meus modelos"), on_click=lambda: ui.navigate.to("/models")).props(
                                    "flat dense no-caps size=xs"
                                )
                        for m in models[:4]:
                            with ui.row().classes("w-full items-center justify-between text-xs py-1"):
                                ui.label(m["name"]).classes("font-medium truncate")
                                ui.badge(m.get("architecture", "F5-TTS")).props("outline color=teal-4")

            # ===== STICKY BOTTOM AUDIO PLAYER DOCK =====
            player_dock_host = ui.column().classes("w-full sticky bottom-3 z-40")

            def close_player_dock():
                player_state["visible"] = False
                player_state["path"] = ""
                render_player_dock()
                render_recent_list()
                render_voices_list()

            def render_player_dock():
                player_dock_host.clear()
                if not player_state["visible"] or not player_state["path"]:
                    return
                with player_dock_host:
                    with ui.row().classes("v2-player-dock items-center gap-3 flex-wrap md:flex-nowrap v2-fade-up"):
                        ui.element("div").classes("v2-voice-orb v2-voice-orb-lg").style(
                            _voice_orb_style(player_state["orb_seed"])
                        )
                        with ui.column().classes("gap-0 min-w-0 max-w-xs"):
                            ui.label(player_state["title"]).classes("text-sm font-semibold truncate w-full")
                            if player_state["subtitle"]:
                                ui.label(player_state["subtitle"]).classes(
                                    "text-[11px] font-mono text-teal-400 truncate"
                                )
                        ui.audio(
                            player_state["path"],
                            controls=True,
                            autoplay=player_state["autoplay"],
                        ).classes("flex-1 min-w-[210px]")
                        with ui.row().classes("items-center gap-1 shrink-0"):
                            ui.button(
                                icon="download",
                                on_click=lambda p=player_state["path"]: ui.download.file(p),
                            ).props("flat round dense").tooltip(t("Baixar WAV"))
                            ui.button(
                                icon="video_library",
                                on_click=lambda p=player_state["path"]: send_to_video_editor(
                                    service, action, [(p, Path(p).name)], "Áudio Studio"
                                ),
                            ).props("flat round dense").tooltip(t("Editor de vídeo"))
                            ui.button(icon="close", on_click=close_player_dock).props("flat round dense").tooltip(
                                t("Fechar player")
                            )

            render_player_dock()

    @ui.page("/voices")
    def voices_page():
        paths = []
        selected_recent = set()

        with shell("Minhas vozes"):
            with ui.row().classes("w-full items-end justify-between flex-wrap gap-3"):
                with ui.column().classes("gap-1"):
                    ui.label(t("Suas vozes e áudios de referência.")).classes("studio-title")
                    ui.label(
                        t(
                            "Gerencie suas vozes salvas e também os áudios de referência enviados ou gravados no microfone."
                        )
                    ).classes("studio-muted text-sm")
                search = (
                    ui.input(placeholder=t("Filtrar vozes e referências…"))
                    .props("outlined dense clearable")
                    .style("width:280px")
                )

            with ui.expansion(
                t("Adicionar nova voz de referência"), icon="add_circle", value=not service.read()["voices"]
            ).classes("w-full"):
                with ui.column().classes("p-4 gap-3 w-full"):
                    name = ui.input(t("Nome da voz"), placeholder=t("Ex.: Minha narração")).props("outlined")
                    upload_status = ui.label(t("Envie uma gravação curta.")).classes("text-sm studio-muted")
                    audio_upload(paths, upload_status, reference=True)
                    transcript = ui.textarea(t("Transcrição da referência (opcional)")).props("outlined rows=2")
                    consent = ui.checkbox(t("Tenho autorização para usar esta gravação"))

                    async def save():
                        if not consent.value:
                            ui.notify(t("Confirme a autorização para usar a gravação."), type="warning")
                            return
                        result = await action(
                            service.save_voice, name.value, paths[-1] if paths else "", transcript.value
                        )
                        if result:
                            ui.notify(t("Voz salva."), type="positive")
                            name.set_value("")
                            transcript.set_value("")
                            cards.refresh()
                            recent_refs.refresh()

                    ui.button(t("Salvar voz"), icon="save", on_click=save).props("unelevated no-caps")

            @ui.refreshable
            def cards():
                q = (search.value or "").strip().lower()
                voices = [
                    v
                    for v in service.read()["voices"]
                    if not q or q in v["name"].lower() or q in (v.get("transcript") or "").lower()
                ]
                ui.label(f"Vozes salvas ({len(voices)})").classes("text-base font-bold pt-1")
                if not voices:
                    with ui.card().classes("studio-card w-full items-center text-center py-6 gap-2"):
                        ui.icon("mic_none", size="34px").classes("studio-muted")
                        ui.label(t("Nenhuma voz salva ainda. Adicione a primeira acima.")).classes(
                            "studio-muted text-sm"
                        )
                    return
                with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 gap-4"):
                    for voice in voices:
                        ref_path = Path(voice["reference"])
                        ref_size = ref_path.stat().st_size if ref_path.is_file() else 0
                        with ui.card().classes("studio-card gap-3"):
                            with ui.row().classes("w-full items-center justify-between gap-2"):
                                with ui.row().classes("items-center gap-2 min-w-0"):
                                    ui.icon("record_voice_over", size="20px").classes("text-teal-400")
                                    ui.label(voice["name"]).classes("text-base font-bold truncate")
                                with ui.row().classes("items-center gap-1"):
                                    ui.button(
                                        t("Criar áudio"), icon="graphic_eq", on_click=lambda: ui.navigate.to("/create")
                                    ).props("flat dense no-caps size=sm")
                                    with (
                                        ui.dialog() as del_dialog,
                                        ui.card().classes("studio-card w-full max-w-lg gap-3"),
                                    ):
                                        ui.label(f'Remover voz "{voice["name"]}"?').classes("text-lg font-bold")
                                        ui.label(
                                            "Você pode remover apenas o cadastro da lista (mantendo o WAV no disco) "
                                            "ou apagar também o arquivo de áudio de referência."
                                        ).classes("studio-muted text-sm")

                                        async def do_remove(vid=voice["id"], delete_file=False, dlg=del_dialog):
                                            freed = await action(service.delete_voice, vid, delete_file)
                                            if freed is not None:
                                                dlg.close()
                                                cards.refresh()
                                                recent_refs.refresh()
                                                msg = (
                                                    f"Voz e áudio removidos ({format_bytes(freed)} liberados)."
                                                    if delete_file and freed
                                                    else "Voz removida da lista."
                                                )
                                                ui.notify(msg, type="positive")

                                        with ui.row().classes("w-full justify-end gap-2 flex-wrap pt-2"):
                                            ui.button("Cancelar", on_click=del_dialog.close).props("flat no-caps")
                                            ui.button(
                                                "Só remover da lista",
                                                on_click=lambda vid=voice["id"], dlg=del_dialog: do_remove(
                                                    vid, False, dlg
                                                ),
                                            ).props("outline no-caps")
                                            ui.button(
                                                f"Apagar voz e áudio ({format_bytes(ref_size)})"
                                                if ref_size
                                                else "Apagar voz e áudio",
                                                icon="delete",
                                                on_click=lambda vid=voice["id"], dlg=del_dialog: do_remove(
                                                    vid, True, dlg
                                                ),
                                            ).props("color=negative unelevated no-caps")

                                    ui.button(icon="delete_outline", on_click=del_dialog.open).props(
                                        "flat round dense color=red-4 size=sm"
                                    ).tooltip("Remover voz ou áudio de referência")
                            ui.label(voice["transcript"] or "Transcrição automática ao gerar.").classes(
                                "studio-muted text-xs line-clamp-2"
                            )
                            if ref_path.is_file():
                                ui.audio(str(ref_path)).classes("w-full")
                            else:
                                ui.badge("Arquivo de áudio ausente", color="red-9", text_color="red-2").props("outline")

            @ui.refreshable
            def recent_refs():
                q = (search.value or "").strip().lower()
                rows = [
                    r
                    for r in service.recent_references()
                    if not q or q in r["name"].lower() or q in (r.get("transcript") or "").lower()
                ]
                valid_paths = {r["path"] for r in rows}
                selected_recent.intersection_update(valid_paths)

                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 pt-3"):
                    with ui.column().classes("gap-0"):
                        ui.label(f"Referências recentes / enviadas ({len(rows)})").classes("text-base font-bold")
                        ui.label(
                            "Gravações do microfone e áudios enviados que aparecem como referência em Criar áudio."
                        ).classes("studio-muted text-xs")
                    if rows:
                        with ui.row().classes("items-center gap-2 flex-wrap"):

                            def toggle_all():
                                if len(selected_recent) == len(rows):
                                    selected_recent.clear()
                                else:
                                    selected_recent.update(r["path"] for r in rows)
                                recent_refs.refresh()

                            ui.button(
                                "Desmarcar todas" if len(selected_recent) == len(rows) and rows else "Selecionar todas",
                                icon="checklist",
                                on_click=toggle_all,
                            ).props("flat dense no-caps size=sm")

                            if selected_recent:
                                with ui.dialog() as bulk_dlg, ui.card().classes("studio-card w-full max-w-lg gap-3"):
                                    ui.label(f"Apagar {len(selected_recent)} áudio(s) de referência?").classes(
                                        "text-lg font-bold"
                                    )
                                    ui.label(
                                        "Os arquivos selecionados serão removidos permanentemente do disco."
                                    ).classes("studio-muted text-sm")

                                    async def run_bulk(dlg=bulk_dlg):
                                        freed_total = 0
                                        removed = 0
                                        for p in list(selected_recent):
                                            res = await action(service.delete_asset, p)
                                            if res is not None:
                                                freed_total += res
                                                removed += 1
                                                selected_recent.discard(p)
                                        dlg.close()
                                        recent_refs.refresh()
                                        cards.refresh()
                                        if removed:
                                            ui.notify(
                                                f"{removed} referência(s) apagada(s) · {format_bytes(freed_total)} liberados.",
                                                type="positive",
                                            )

                                    with ui.row().classes("w-full justify-end gap-2"):
                                        ui.button("Cancelar", on_click=bulk_dlg.close).props("flat no-caps")
                                        ui.button("Apagar selecionadas", icon="delete", on_click=run_bulk).props(
                                            "color=negative unelevated no-caps"
                                        )

                                ui.button(
                                    f"Apagar selecionadas ({len(selected_recent)})",
                                    icon="delete",
                                    on_click=bulk_dlg.open,
                                ).props("color=negative unelevated dense no-caps size=sm")

                if not rows:
                    ui.label("Nenhum áudio de referência recente fora de Minhas vozes.").classes("studio-muted text-sm")
                    return

                with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 gap-4"):
                    for ref in rows:
                        ref_path = Path(ref["path"])
                        size_bytes = ref_path.stat().st_size if ref_path.is_file() else 0
                        with ui.card().classes("studio-card gap-2.5"):
                            with ui.row().classes("w-full items-center justify-between gap-2"):
                                with ui.row().classes("items-center gap-2 min-w-0 flex-1"):

                                    def on_check(e, p=ref["path"]):
                                        if e.value:
                                            selected_recent.add(p)
                                        else:
                                            selected_recent.discard(p)
                                        recent_refs.refresh()

                                    ui.checkbox(value=ref["path"] in selected_recent, on_change=on_check).props("dense")
                                    ui.label(ref["name"]).classes("font-semibold text-sm truncate")
                                ui.badge(format_bytes(size_bytes)).props("outline color=teal-4")
                            ui.label(ref["recorded_at"]).classes("text-[11px] font-mono studio-muted")
                            if ref.get("transcript"):
                                ui.label(ref["transcript"]).classes("text-xs studio-muted line-clamp-2")
                            ui.audio(ref["path"]).classes("w-full")
                            with ui.row().classes("w-full items-center justify-between gap-2"):
                                with ui.dialog() as save_dlg, ui.card().classes("studio-card w-full max-w-md gap-3"):
                                    ui.label("Salvar em Minhas vozes").classes("text-base font-bold")
                                    v_name = ui.input("Nome da voz", value=Path(ref["name"]).stem).props("outlined")
                                    v_txt = ui.textarea(
                                        "Transcrição (opcional)", value=ref.get("transcript", "")
                                    ).props("outlined rows=2")

                                    async def save_ref(p=ref["path"], n=v_name, tx=v_txt, dlg=save_dlg):
                                        saved = await action(service.save_voice, n.value, p, tx.value)
                                        if saved:
                                            dlg.close()
                                            cards.refresh()
                                            recent_refs.refresh()
                                            ui.notify("Voz salva em Minhas vozes.", type="positive")

                                    with ui.row().classes("w-full justify-end gap-2"):
                                        ui.button("Cancelar", on_click=save_dlg.close).props("flat no-caps")
                                        ui.button("Salvar voz", icon="save", on_click=save_ref).props(
                                            "unelevated no-caps"
                                        )

                                ui.button("Salvar como voz", icon="bookmark_add", on_click=save_dlg.open).props(
                                    "flat dense no-caps size=sm"
                                )

                                with ui.dialog() as rm_dlg, ui.card().classes("studio-card w-full max-w-md gap-3"):
                                    ui.label("Apagar áudio de referência?").classes("text-base font-bold")
                                    ui.label(f"{ref['name']} ({format_bytes(size_bytes)})").classes(
                                        "text-xs font-mono studio-muted"
                                    )

                                    async def delete_ref(p=ref["path"], dlg=rm_dlg):
                                        freed = await action(service.delete_asset, p)
                                        if freed is not None:
                                            dlg.close()
                                            selected_recent.discard(p)
                                            recent_refs.refresh()
                                            cards.refresh()
                                            ui.notify(
                                                f"Referência apagada ({format_bytes(freed)} liberados).",
                                                type="positive",
                                            )

                                    with ui.row().classes("w-full justify-end gap-2"):
                                        ui.button("Cancelar", on_click=rm_dlg.close).props("flat no-caps")
                                        ui.button("Apagar áudio", icon="delete", on_click=delete_ref).props(
                                            "color=negative unelevated no-caps"
                                        )

                                ui.button("Apagar", icon="delete_outline", on_click=rm_dlg.open).props(
                                    "flat dense no-caps color=red-4 size=sm"
                                )

            def on_search(_):
                cards.refresh()
                recent_refs.refresh()

            search.on_value_change(on_search)
            cards()
            recent_refs()

    @ui.page("/history")
    def history_page():
        with shell("Histórico"):
            with ui.row().classes("w-full items-end justify-between flex-wrap gap-3"):
                with ui.column().classes("gap-1"):
                    ui.label(t("Tudo o que você criou.")).classes("studio-title")
                    count_label = ui.label("").classes("studio-muted text-sm")
                search = (
                    ui.input(placeholder="Buscar texto ou modelo…")
                    .props("outlined dense clearable")
                    .style("width:280px")
                )

            @ui.refreshable
            def render_history():
                all_entries = service.read()["history"]
                count_label.set_text(f"{len(all_entries)} registro(s) salvo(s) no workspace local.")
                q = (search.value or "").strip().lower()
                filtered = [
                    e
                    for e in all_entries
                    if not q or q in (e.get("text") or "").lower() or q in (e.get("model_name") or "").lower()
                ]
                if not filtered:
                    with ui.card().classes("studio-card w-full items-center text-center py-10 gap-3"):
                        ui.icon("graphic_eq", size="42px", color="primary")
                        ui.label(t("Seu primeiro áudio vai aparecer aqui."))
                        ui.button(t("Criar áudio"), on_click=lambda: ui.navigate.to("/create")).props(
                            "unelevated no-caps"
                        )
                    return
                with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 gap-4"):
                    for entry in filtered:
                        audio_file = Path(entry["path"]) if entry.get("path") else None
                        exists = bool(audio_file and audio_file.is_file())
                        size_bytes = audio_file.stat().st_size if exists else 0
                        with ui.card().classes("studio-card gap-3"):
                            with ui.row().classes("w-full items-start justify-between gap-2"):
                                ui.label(entry["text"]).classes("font-semibold text-sm flex-1 leading-snug")
                                if entry.get("rating"):
                                    ui.badge(t(entry["rating"])).props("outline color=teal-4")
                            with ui.row().classes("w-full items-center gap-2 flex-wrap text-xs studio-muted"):
                                ui.label(entry["created_at"][:19].replace("T", " ") + " UTC").classes("font-mono")
                                if entry.get("model_name") or entry.get("checkpoint"):
                                    model_label = entry.get("model_name") or Path(entry["checkpoint"]).name
                                    ui.badge(model_label).props("outline color=teal-5")
                                if size_bytes:
                                    ui.label(format_bytes(size_bytes)).classes("font-mono")
                            if exists:
                                ui.audio(str(audio_file)).classes("w-full")
                                with ui.row().classes("w-full items-center justify-between gap-2"):
                                    ui.button(
                                        t("Baixar WAV"),
                                        icon="download",
                                        on_click=lambda path=str(audio_file): ui.download.file(path),
                                    ).props("flat dense no-caps size=sm")
                                    if entry.get("note"):
                                        ui.label(entry["note"]).classes("text-xs studio-muted truncate flex-1")

                                    with ui.dialog() as del_dlg, ui.card().classes("studio-card w-full max-w-md gap-3"):
                                        ui.label("Apagar este áudio do histórico?").classes("text-base font-bold")
                                        ui.label(
                                            f"O arquivo ({format_bytes(size_bytes)}) será apagado do disco e removido da biblioteca."
                                        ).classes("studio-muted text-sm")

                                        async def delete_hist(path=str(audio_file), dlg=del_dlg):
                                            freed = await action(service.delete_asset, path)
                                            if freed is not None:
                                                dlg.close()
                                                render_history.refresh()
                                                ui.notify(
                                                    f"Áudio apagado ({format_bytes(freed)} liberados).", type="positive"
                                                )

                                        with ui.row().classes("w-full justify-end gap-2"):
                                            ui.button("Cancelar", on_click=del_dlg.close).props("flat no-caps")
                                            ui.button("Apagar áudio", icon="delete", on_click=delete_hist).props(
                                                "color=negative unelevated no-caps"
                                            )

                                    ui.button("Apagar", icon="delete_outline", on_click=del_dlg.open).props(
                                        "flat dense no-caps color=red-4 size=sm"
                                    )

            search.on_value_change(lambda _: render_history.refresh())
            render_history()

    @ui.page("/files")
    def files_page_v2():
        state = {"selected": set(), "limit": 24}

        with shell("Biblioteca de áudios"):
            with ui.row().classes("w-full items-end justify-between flex-wrap gap-3"):
                with ui.column().classes("gap-1"):
                    ui.label(t("Biblioteca de arquivos e áudios")).classes("studio-title")
                    ui.label(
                        t("Ouça, baixe, recorte, salve como referência ou apague áudios individualmente e em lote.")
                    ).classes("studio-muted text-sm")

            with ui.card().classes("studio-card w-full gap-3"):
                with ui.row().classes("w-full items-end flex-wrap gap-3"):
                    search = (
                        ui.input(placeholder=t("Buscar por nome, caminho ou texto…"))
                        .props("outlined dense clearable")
                        .style("flex:1 1 260px;width:auto")
                    )
                    category_filter = (
                        ui.select(
                            {
                                cat: t(cat)
                                for cat in (
                                    "Todos",
                                    "Áudio gerado",
                                    "Referência salva",
                                    "Upload de áudio",
                                    "Áudio editado",
                                    "Legenda ou texto",
                                )
                            },
                            value="Todos",
                            label=t("Categoria"),
                        )
                        .props("outlined dense")
                        .style("width:210px")
                    )
                with ui.expansion(t("Organizar em pasta externa (copiar / mover)"), icon="drive_file_move").classes(
                    "w-full"
                ):
                    with ui.column().classes("p-3 gap-2 w-full"):
                        destination = ui.input(
                            t("Pasta de destino"), placeholder="C:\\Users\\Você\\Music\\F5 Studio"
                        ).props("outlined dense")
                        ui.label(t("Copiar mantém o arquivo original; mover atualiza os vínculos do Studio.")).classes(
                            "text-xs studio-muted"
                        )

            state["assets"] = None

            def reload_assets():
                state["assets"] = service.asset_inventory()
                inventory.refresh()

            @ui.refreshable
            def inventory():
                if state["assets"] is None:
                    state["assets"] = service.asset_inventory()
                all_files = state["assets"]
                query = (search.value or "").strip().casefold()
                selected_category = category_filter.value
                files = [
                    item
                    for item in all_files
                    if (selected_category == "Todos" or item["category"] == selected_category)
                    and (
                        not query
                        or query in item["name"].casefold()
                        or query in item["path"].casefold()
                        or any(query in usage.casefold() for usage in item["uses"])
                    )
                ]
                valid_paths = {item["path"] for item in files}
                state["selected"].intersection_update(valid_paths)
                total_size = sum(item["size"] for item in files)
                visible = files[: state["limit"]]
                selected_size = sum(item["size"] for item in files if item["path"] in state["selected"])

                # Summary & Bulk Actions Toolbar
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                    ui.label(f"{len(files)} arquivo(s) · {format_bytes(total_size)} no total").classes(
                        "font-semibold text-sm"
                    )
                    if files:
                        with ui.row().classes("items-center gap-2 flex-wrap"):

                            def toggle_visible():
                                vis_paths = {item["path"] for item in visible}
                                if vis_paths and vis_paths.issubset(state["selected"]):
                                    state["selected"].difference_update(vis_paths)
                                else:
                                    state["selected"].update(vis_paths)
                                inventory.refresh()

                            ui.button(
                                "Desmarcar visíveis"
                                if visible and all(i["path"] in state["selected"] for i in visible)
                                else f"Selecionar visíveis ({len(visible)})",
                                icon="checklist",
                                on_click=toggle_visible,
                            ).props("flat dense no-caps size=sm")

                            if state["selected"]:
                                with ui.dialog() as bulk_dlg, ui.card().classes("studio-card w-full max-w-lg gap-3"):
                                    ui.label(f"Apagar {len(state['selected'])} arquivo(s) selecionado(s)?").classes(
                                        "text-lg font-bold"
                                    )
                                    ui.label(
                                        f"Espaço a liberar: {format_bytes(selected_size)}. "
                                        "Vínculos no histórico serão limpos; vozes em uso por projetos continuam protegidas."
                                    ).classes("studio-muted text-sm")

                                    async def delete_selected(dlg=bulk_dlg):
                                        freed_total = 0
                                        deleted = 0
                                        for path in list(state["selected"]):
                                            res = await action(service.delete_asset, path)
                                            if res is not None:
                                                freed_total += res
                                                deleted += 1
                                                state["selected"].discard(path)
                                        dlg.close()
                                        reload_assets()
                                        if deleted:
                                            ui.notify(
                                                f"{deleted} arquivo(s) apagado(s) · {format_bytes(freed_total)} liberados.",
                                                type="positive",
                                            )

                                    with ui.row().classes("w-full justify-end gap-2"):
                                        ui.button("Cancelar", on_click=bulk_dlg.close).props("flat no-caps")
                                        ui.button("Apagar selecionados", icon="delete", on_click=delete_selected).props(
                                            "color=negative unelevated no-caps"
                                        )

                                ui.button(
                                    f"Apagar selecionados ({len(state['selected'])} · {format_bytes(selected_size)})",
                                    icon="delete",
                                    on_click=bulk_dlg.open,
                                ).props("color=negative unelevated dense no-caps size=sm")

                if not files:
                    with ui.card().classes("studio-card w-full items-center text-center py-8 gap-2"):
                        ui.icon("folder_off", size="36px").classes("studio-muted")
                        ui.label("Nenhum arquivo corresponde ao filtro atual.").classes("studio-muted text-sm")
                    return

                with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 gap-4"):
                    for item in visible:
                        is_audio = item["name"].lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"))
                        with ui.card().classes("studio-card gap-2.5"):
                            with ui.row().classes("w-full items-center justify-between gap-2"):
                                with ui.row().classes("items-center gap-2 min-w-0 flex-1"):

                                    def on_sel(e, p=item["path"]):
                                        if e.value:
                                            state["selected"].add(p)
                                        else:
                                            state["selected"].discard(p)
                                        inventory.refresh()

                                    ui.checkbox(value=item["path"] in state["selected"], on_change=on_sel).props(
                                        "dense"
                                    )
                                    ui.badge(item["category"]).props("outline color=teal-4")
                                    ui.label(item["name"]).classes("font-semibold text-sm truncate")
                                ui.label(format_bytes(item["size"])).classes("text-xs font-mono studio-muted")

                            if item["uses"]:
                                ui.label(" · ".join(item["uses"][:2])).classes("text-xs studio-muted line-clamp-1")
                            elif item["category"] == "Upload de áudio":
                                ui.label("Referência enviada (ainda não salva em Minhas vozes).").classes(
                                    "text-xs studio-muted"
                                )
                            else:
                                ui.label("Sem vínculo ativo no histórico ou vozes.").classes("text-xs studio-muted")

                            if is_audio:
                                ui.audio(item["path"]).classes("w-full")

                            with ui.row().classes("w-full items-center justify-between flex-wrap gap-1 pt-1"):
                                with ui.row().classes("items-center gap-1 flex-wrap"):
                                    ui.button(
                                        "Baixar",
                                        icon="download",
                                        on_click=lambda path=item["path"]: ui.download.file(path),
                                    ).props("flat dense no-caps size=sm")

                                    if is_audio:
                                        with (
                                            ui.dialog() as v_dlg,
                                            ui.card().classes("studio-card w-full max-w-md gap-3"),
                                        ):
                                            ui.label("Salvar como voz de referência").classes("text-base font-bold")
                                            v_name = ui.input("Nome da voz", value=Path(item["name"]).stem).props(
                                                "outlined"
                                            )
                                            v_txt = ui.textarea("Texto falado no áudio (opcional)").props(
                                                "outlined rows=2"
                                            )

                                            async def save_as_voice(p=item["path"], n=v_name, tx=v_txt, dlg=v_dlg):
                                                saved = await action(service.save_voice, n.value, p, tx.value)
                                                if saved:
                                                    dlg.close()
                                                    reload_assets()
                                                    ui.notify("Referência adicionada a Minhas vozes.", type="positive")

                                            with ui.row().classes("w-full justify-end gap-2"):
                                                ui.button("Cancelar", on_click=v_dlg.close).props("flat no-caps")
                                                ui.button(
                                                    "Salvar voz", icon="record_voice_over", on_click=save_as_voice
                                                ).props("unelevated no-caps")

                                        ui.button("Usar como voz", icon="record_voice_over", on_click=v_dlg.open).props(
                                            "flat dense no-caps size=sm"
                                        )

                                        # Lazy on-demand trim dialog (zero upfront waveform overhead!)
                                        with (
                                            ui.dialog() as trim_dlg,
                                            ui.card().classes("studio-card w-full max-w-lg gap-3"),
                                        ):
                                            ui.label(f"Cortar: {item['name']}").classes("text-base font-bold")
                                            trim_box = ui.column().classes("w-full gap-2")

                                            async def open_trim(p=item["path"], box=trim_box, dlg=trim_dlg):
                                                box.clear()
                                                wf = await action(service.audio_waveform, p)
                                                if not wf:
                                                    return
                                                dur = wf["duration"]
                                                with box:
                                                    ui.label(
                                                        f"Duração: {format_time(dur)} · {wf['sample_rate']} Hz"
                                                    ).classes("text-xs font-mono studio-muted")
                                                    s_val = ui.number(
                                                        "Início (s)", value=0.0, min=0.0, max=dur, step=0.1
                                                    ).props("outlined dense")
                                                    e_val = ui.number(
                                                        "Fim (s)", value=round(dur, 2), min=0.1, max=dur, step=0.1
                                                    ).props("outlined dense")

                                                    async def do_trim():
                                                        created = await action(
                                                            service.trim_audio, p, s_val.value, e_val.value
                                                        )
                                                        if created:
                                                            dlg.close()
                                                            reload_assets()
                                                            ui.notify("Recorte salvo na biblioteca.", type="positive")

                                                    with ui.row().classes("w-full justify-end gap-2 pt-2"):
                                                        ui.button("Cancelar", on_click=dlg.close).props("flat no-caps")
                                                        ui.button(
                                                            "Criar recorte WAV", icon="content_cut", on_click=do_trim
                                                        ).props("unelevated no-caps")
                                                dlg.open()

                                        ui.button("Cortar", icon="content_cut", on_click=open_trim).props(
                                            "flat dense no-caps size=sm"
                                        )

                                    if asset_kind(item["path"]):
                                        ui.button(
                                            "Editor",
                                            icon="video_library",
                                            on_click=lambda asset=item: send_to_video_editor(
                                                service, action, [(asset["path"], asset["name"])], asset["name"]
                                            ),
                                        ).props("flat dense no-caps size=sm")

                                    async def do_org(src=item["path"], nm=item["name"], move=False):
                                        res = await action(service.organize_asset, src, destination.value, nm, move)
                                        if res:
                                            reload_assets()
                                            ui.notify(
                                                ("Movido para: " if move else "Copiado para: ") + res["path"],
                                                type="positive",
                                            )

                                    ui.button(
                                        icon="content_copy",
                                        on_click=lambda src=item["path"], nm=item["name"]: do_org(src, nm, False),
                                    ).props("flat round dense size=sm").tooltip("Copiar para pasta de destino")
                                    ui.button(
                                        icon="drive_file_move",
                                        on_click=lambda src=item["path"], nm=item["name"]: do_org(src, nm, True),
                                    ).props("flat round dense size=sm").tooltip("Mover para pasta de destino")

                                with ui.dialog() as confirm, ui.card().classes("studio-card w-full max-w-md gap-3"):
                                    ui.label("Apagar este arquivo da biblioteca?").classes("text-base font-bold")
                                    ui.label(f"{item['name']} ({format_bytes(item['size'])})").classes(
                                        "text-xs font-mono studio-muted break-all"
                                    )
                                    ui.label(
                                        "O arquivo será apagado do disco e vínculos no histórico serão removidos."
                                    ).classes("studio-muted text-xs")

                                    async def delete_one(src=item["path"], dlg=confirm):
                                        freed = await action(service.delete_asset, src)
                                        if freed is not None:
                                            dlg.close()
                                            state["selected"].discard(src)
                                            reload_assets()
                                            ui.notify(
                                                f"Arquivo apagado ({format_bytes(freed)} liberados).", type="positive"
                                            )

                                    with ui.row().classes("w-full justify-end gap-2"):
                                        ui.button("Cancelar", on_click=confirm.close).props("flat no-caps")
                                        ui.button("Apagar arquivo", icon="delete", on_click=delete_one).props(
                                            "color=negative unelevated no-caps"
                                        )

                                ui.button("Apagar", icon="delete_outline", on_click=confirm.open).props(
                                    "flat dense no-caps color=red-4 size=sm"
                                )

                if len(files) > state["limit"]:

                    def load_more():
                        state["limit"] += 24
                        inventory.refresh()

                    with ui.row().classes("w-full justify-center pt-2"):
                        ui.button(
                            f"Mostrar mais ({len(files) - state['limit']} restantes)",
                            icon="expand_more",
                            on_click=load_more,
                        ).props("outline no-caps")

            def reset_filter(_):
                state["limit"] = 24
                inventory.refresh()

            search.on_value_change(reset_filter)
            category_filter.on_value_change(reset_filter)
            inventory()

    def render_models_manager(*, show_hero=False):
        inv_initial = service.model_inventory()
        total_initial = sum(m["size"] for m in inv_initial)
        cb_ready = chatterbox.chatterbox_python(service.home).is_file()
        qwen_ready = qwen3_tts.installed(service.home)

        if show_hero:
            with ui.column().classes("studio-hero w-full gap-4"):
                with ui.row().classes("w-full items-start justify-between flex-wrap gap-4"):
                    with ui.column().classes("gap-1.5 max-w-2xl"):
                        ui.label(t("CENTRAL DE MODELOS E CHECKPOINTS")).classes(
                            "text-xs font-bold tracking-[0.18em] text-teal-300"
                        )
                        ui.label(t("Seus modelos, sem substituir o original.")).classes("studio-title")
                        ui.label(
                            t(
                                "Cadastre checkpoints em português, exporte versões INT8 leves para CPU, "
                                "acompanhe o espaço em disco e remova arquivos gerenciados com segurança."
                            )
                        ).classes("studio-muted text-sm")
                    with ui.row().classes("gap-2 flex-wrap"):
                        ui.button(
                            t("Ir para Criar áudio"), icon="graphic_eq", on_click=lambda: ui.navigate.to("/create")
                        ).props("unelevated no-caps color=teal-5")
                        ui.button(
                            t("Treinar voz"), icon="model_training", on_click=lambda: ui.navigate.to("/training")
                        ).props("outline no-caps color=teal-2")
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    ui.label(f"{len(inv_initial)} modelo(s) · {format_bytes(total_initial)} no disco").classes(
                        "v2-chip"
                    )
                    ui.label("F5-TTS · CUDA Graph").classes("v2-chip")
                    if cb_ready:
                        ui.label("Chatterbox V3 · CUDA Graph").classes("v2-chip")
                    if qwen_ready:
                        ui.label("Qwen3-TTS 0.6B/1.7B · CUDA Graph").classes("v2-chip")

        # Side-by-side Action Cards: Register Model + Export INT8 for CPU
        with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-3 gap-4"):
            with ui.card().classes("studio-card lg:col-span-2 gap-3"):
                with ui.row().classes("items-center gap-2"):
                    with ui.element("div").classes("v2-icon-box"):
                        ui.icon("add_box", size="20px")
                    with ui.column().classes("gap-0"):
                        ui.label(t("Cadastrar novo modelo")).classes("font-bold text-base")
                        ui.label(t("Envie o checkpoint (.safetensors / .pt / .ckpt) ou cole o caminho local.")).classes(
                            "studio-muted text-xs"
                        )

                with ui.row().classes("w-full gap-3 flex-wrap"):
                    m_name = (
                        ui.input(t("Nome do modelo"), placeholder=t("Ex.: Meu modelo em português"))
                        .props("outlined dense")
                        .classes("flex-1")
                    )
                    m_arch = (
                        ui.select(
                            {
                                "F5TTS_v1_Base": t("F5-TTS v1 Base"),
                                "F5TTS_Base": t("F5-TTS Base (anterior)"),
                                "F5TTS_Base_bigvgan": "F5-TTS Base · BigVGAN",
                                "E2TTS_Base": t("E2-TTS Base"),
                            },
                            value="F5TTS_v1_Base",
                            label=t("Arquitetura usada no treinamento"),
                        )
                        .props("outlined dense")
                        .style("width:230px")
                    )

                with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 gap-3"):
                    m_ckpt = ui.input(
                        t("Caminho do checkpoint"), placeholder="C:\\Modelos\\portugues.safetensors"
                    ).props("outlined dense")
                    m_vocab = ui.input(
                        t("Caminho do vocab.txt (opcional)"), placeholder="Deixe vazio para vocabulário original"
                    ).props("outlined dense")

                async def recv_model_file(event, target, is_vocab=False):
                    try:
                        limit = 5_000_000 if is_vocab else 5_000_000_000
                        if event.file.size() > limit:
                            raise ValueError("O arquivo excede o tamanho permitido.")
                        dest = service.model_upload_path(event.file.name)
                        await event.file.save(dest)
                        target.set_value(str(dest))
                        ui.notify(t("Arquivo recebido. Clique em Cadastrar modelo para concluir."), type="positive")
                    except Exception as error:
                        ui.notify(t(str(error)), type="negative")

                with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 gap-3"):
                    ui.upload(
                        label=t("Escolher arquivo do modelo"),
                        auto_upload=True,
                        max_files=1,
                        max_file_size=5_000_000_000,
                        on_upload=lambda e: recv_model_file(e, m_ckpt, False),
                    ).props('accept=".pt,.pth,.ckpt,.safetensors"').classes("w-full")
                    ui.upload(
                        label=t("Escolher vocab.txt"),
                        auto_upload=True,
                        max_files=1,
                        max_file_size=5_000_000,
                        on_upload=lambda e: recv_model_file(e, m_vocab, True),
                    ).props('accept=".txt"').classes("w-full")

                async def add_model():
                    res = await action(service.register_model, m_name.value, m_ckpt.value, m_vocab.value, m_arch.value)
                    if res:
                        m_name.set_value("")
                        m_ckpt.set_value("")
                        m_vocab.set_value("")
                        int8_source.set_options(service.model_choices())
                        render_inventory.refresh()
                        ui.notify(
                            t("Modelo cadastrado. Selecione-o em Criar áudio ou Regravar áudio."), type="positive"
                        )

                with ui.row().classes("w-full justify-end pt-1"):
                    ui.button(t("Cadastrar modelo"), icon="add", on_click=add_model).props("unelevated no-caps")

            with ui.card().classes("studio-card gap-3"):
                with ui.row().classes("items-center gap-2"):
                    with ui.element("div").classes("v2-icon-box"):
                        ui.icon("compress", size="20px")
                    with ui.column().classes("gap-0"):
                        ui.label(t("Exportar checkpoint INT8 para CPU")).classes("font-bold text-base")
                        ui.label("Gera uma cópia leve (~4× menor) para rodar sem GPU.").classes("studio-muted text-xs")

                int8_source = ui.select(service.model_choices(), label=t("Modelo de origem")).props("outlined dense")
                int8_name = ui.input(t("Nome da cópia INT8"), placeholder="Ex.: Português 2 INT8").props(
                    "outlined dense"
                )
                int8_result = ui.label("").classes("text-xs font-mono text-teal-400")

                async def quantize():
                    int8_btn.disable()
                    int8_result.set_text(t("Quantizando pesos…"))
                    try:
                        res = await action(service.quantize_model, int8_source.value, int8_name.value)
                        if res:
                            int8_result.set_text(
                                f"Pronto · {format_bytes(res['source_size'])} → {format_bytes(res['size'])}"
                            )
                            int8_name.set_value("")
                            int8_source.set_options(service.model_choices())
                            render_inventory.refresh()
                            ui.notify("Cópia INT8 criada e cadastrada.", type="positive")
                        else:
                            int8_result.set_text("")
                    finally:
                        int8_btn.enable()

                ui.space()
                int8_btn = (
                    ui.button(t("Criar cópia INT8"), icon="compress", on_click=quantize)
                    .props("outline no-caps")
                    .classes("w-full")
                )

        # Inventory Header + Search
        with ui.row().classes("w-full items-end justify-between flex-wrap gap-3 pt-2"):
            with ui.column().classes("gap-0"):
                ui.label(t("Inventário de modelos")).classes("text-base font-bold")
                inv_summary = ui.label("").classes("text-xs font-mono studio-muted")
            model_search = (
                ui.input(placeholder=t("Filtrar modelos…")).props("outlined dense clearable").style("width:260px")
            )

        @ui.refreshable
        def render_inventory():
            all_items = service.model_inventory()
            total_bytes = sum(m["size"] for m in all_items)
            inv_summary.set_text(f"{len(all_items)} modelo(s) cadastrado(s) · {format_bytes(total_bytes)} no disco")

            q = (model_search.value or "").strip().lower()
            items = [
                m
                for m in all_items
                if not q
                or q in m["name"].lower()
                or q in (m.get("architecture") or "").lower()
                or q in (m.get("checkpoint") or "").lower()
            ]
            if not items:
                with ui.card().classes("studio-card w-full items-center text-center py-8 gap-2"):
                    ui.icon("inventory_2", size="36px").classes("studio-muted")
                    ui.label(t("Nenhum modelo personalizado cadastrado.")).classes("studio-muted text-sm")
                return

            with ui.element("div").classes("w-full grid grid-cols-1 md:grid-cols-2 gap-4"):
                for item in items:
                    with ui.card().classes("studio-card gap-3"):
                        with ui.row().classes("w-full items-start justify-between gap-2"):
                            with ui.row().classes("items-center gap-2.5 min-w-0 flex-1"):
                                with ui.element("div").classes("v2-icon-box"):
                                    ui.icon("memory" if not item.get("quantized") else "compress", size="20px")
                                with ui.column().classes("gap-0 min-w-0 flex-1"):
                                    ui.label(item["name"]).classes("font-bold text-base truncate")
                                    ui.label(item["architecture"]).classes("text-xs font-mono studio-muted")
                            ui.badge(format_bytes(item["size"])).props("outline color=teal-4")

                        with ui.row().classes("w-full gap-1.5 flex-wrap"):
                            if item.get("quantized"):
                                ui.badge("INT8 · CPU", color="teal-9", text_color="teal-2").props("outline")
                            if item.get("managed"):
                                ui.badge("Local gerenciado").props("outline color=teal-5")
                            else:
                                ui.badge("Arquivo externo").props("outline color=slate-5")
                            if item.get("orphan"):
                                ui.badge("Não cadastrado", color="amber-9", text_color="amber-2").props("outline")
                            if not item["exists"]:
                                ui.badge(t("Arquivo não encontrado"), color="red-9", text_color="red-2").props(
                                    "outline"
                                )
                            if item["in_use"]:
                                ui.badge("Em uso por projeto", color="amber-9", text_color="amber-2").props("outline")

                        with ui.column().classes("studio-tool-card w-full p-2.5 gap-1"):
                            ui.label(item["checkpoint"]).classes("text-[11px] font-mono studio-muted break-all")
                            vocab_label = Path(item["vocabulary"]).name if item.get("vocabulary") else t("original")
                            ui.label(f"Vocabulário: {vocab_label}").classes("text-[11px] font-mono studio-muted")

                        if item["in_use"]:
                            msg = (
                                t("Este checkpoint está selecionado como entrada de um treino.")
                                if item.get("training_input")
                                else t(
                                    "Em uso por uma história ou projeto. Troque o modelo nesses trabalhos antes de remover."
                                )
                            )
                            ui.label(msg).classes("text-xs text-amber-400")

                        with ui.dialog() as confirm, ui.card().classes("studio-card w-full max-w-lg gap-3"):
                            ui.label(f'Remover "{item["name"]}"?').classes("text-lg font-bold")
                            ui.label(
                                t(
                                    "O cadastro será removido. A exclusão dos arquivos gerenciados pelo Studio é opcional e libera espaço no disco."
                                )
                            ).classes("studio-muted text-sm")
                            delete_files = ui.checkbox(
                                f"Apagar também o checkpoint local ({format_bytes(item['size'])})",
                                value=bool(item["managed"]),
                            )
                            delete_files.set_enabled(bool(item["managed"]))
                            if item.get("project_checkpoint"):
                                ui.label(
                                    t(
                                        "A exclusão apaga esta versão da pasta ckpts do projeto; os dados de treino e o vocabulário são preservados."
                                    )
                                ).classes("text-xs text-amber-400")
                            ui.label(t("Arquivos externos e vocabulários compartilhados são preservados.")).classes(
                                "text-xs studio-muted"
                            )

                            async def do_remove_model(mid=item["id"], cb=delete_files, dlg=confirm):
                                freed = await action(service.delete_model, mid, cb.value)
                                if freed is not None:
                                    dlg.close()
                                    int8_source.set_options(service.model_choices())
                                    render_inventory.refresh()
                                    if freed:
                                        ui.notify(
                                            t("Modelo removido. Espaço liberado: ") + format_bytes(freed),
                                            type="positive",
                                        )
                                    else:
                                        ui.notify(
                                            t("Cadastro removido; os arquivos foram preservados."), type="positive"
                                        )

                            with ui.row().classes("w-full justify-end gap-2 pt-2"):
                                ui.button(t("Cancelar"), on_click=confirm.close).props("flat no-caps")
                                ui.button(t("Remover modelo"), icon="delete", on_click=do_remove_model).props(
                                    "color=negative unelevated no-caps"
                                )

                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2 pt-1"):
                            with ui.row().classes("items-center gap-1 flex-wrap"):
                                ui.button(
                                    "Usar em Criar áudio", icon="graphic_eq", on_click=lambda: ui.navigate.to("/create")
                                ).props("flat dense no-caps size=sm")
                                if item.get("quantized"):
                                    ui.button(
                                        t("Baixar pesos INT8"),
                                        icon="download",
                                        on_click=lambda m=item: ui.download.file(
                                            m["checkpoint"], filename="modelo-int8.safetensors"
                                        ),
                                    ).props("flat dense no-caps size=sm")
                                    if item.get("vocabulary"):
                                        ui.button(
                                            t("Baixar vocabulário"),
                                            icon="description",
                                            on_click=lambda m=item: ui.download.file(
                                                m["vocabulary"], filename="vocab.txt"
                                            ),
                                        ).props("flat dense no-caps size=sm")

                            rem_btn = ui.button(t("Remover"), icon="delete_outline", on_click=confirm.open).props(
                                "flat dense no-caps color=red-4 size=sm"
                            )
                            rem_btn.set_enabled(not item["in_use"])

        model_search.on_value_change(lambda _: render_inventory.refresh())
        render_inventory()

    @ui.page("/models")
    def models_page_v2():
        with shell("Meus modelos"):
            render_models_manager(show_hero=True)

    @ui.page("/settings")
    def settings_page():
        with shell("Configurações"):
            with ui.row().classes("w-full items-end justify-between flex-wrap gap-3"):
                with ui.column().classes("gap-1"):
                    ui.label(t("Controle o seu estúdio.")).classes("studio-title")
                    ui.label(
                        t("Ajuste qualidade de GPU, gerencie seus modelos personalizados, pronúncias e cache offline.")
                    ).classes("studio-muted text-sm")

            hardware, settings = service.hardware(), service.read()["settings"]

            with ui.tabs().classes("w-full").props("align=left dense no-caps indicator-color=teal-4") as tabs:
                tab_motor = ui.tab("motor", label=t("Motor e Estúdio"), icon="tune")
                tab_models = ui.tab("modelos", label=t("Modelos (Adicionar / Remover)"), icon="inventory_2")
                tab_adv = ui.tab("avancado", label=t("Pronúncia e TensorRT"), icon="spellcheck")

            with ui.tab_panels(tabs, value=tab_motor).classes("w-full bg-transparent"):
                with ui.tab_panel(tab_motor).classes("p-0 pt-4"):
                    with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-2 gap-4"):
                        with ui.card().classes("studio-card gap-3"):
                            with ui.row().classes("items-center gap-2"):
                                ui.icon("tune", size="22px").classes("text-teal-400")
                                ui.label(t("Motor e qualidade (F5-TTS)")).classes("font-bold text-base")
                            device = ui.select(
                                {"auto": t("Automático"), "cuda": t("NVIDIA / CUDA"), "cpu": t("CPU")},
                                value=settings["device"],
                                label=t("Onde gerar o áudio"),
                            ).props("outlined")
                            steps = ui.select(
                                {
                                    16: t("Rápido · 16 etapas"),
                                    32: t("Equilibrado · 32 etapas"),
                                    48: t("Mais etapas · 48"),
                                },
                                value=settings["steps"],
                                label=t("Etapas de geração"),
                            ).props("outlined")
                            with ui.row().classes("w-full gap-3"):
                                speed = (
                                    ui.number(
                                        t("Velocidade (1 = padrão)"), value=settings["speed"], min=0.3, max=2, step=0.1
                                    )
                                    .props("outlined")
                                    .classes("flex-1")
                                )
                                precision = (
                                    ui.select(
                                        {"fp16": "FP16", "fp32": "FP32"},
                                        value=settings.get("precision", "fp16"),
                                        label=t("Precisão na GPU"),
                                    )
                                    .props("outlined")
                                    .classes("flex-1")
                                )

                            async def save():
                                try:
                                    await run.io_bound(
                                        service.settings, device.value, steps.value, speed.value, precision.value
                                    )
                                    ui.notify(t("Configurações salvas."), type="positive")
                                except Exception as error:
                                    ui.notify(t(str(error)), type="negative")

                            ui.button(t("Salvar configurações"), icon="save", on_click=save).props("unelevated no-caps")

                        with ui.column().classes("gap-4"):
                            with ui.card().classes("studio-card w-full gap-3"):
                                with ui.row().classes("items-center gap-2"):
                                    ui.icon("translate", size="22px").classes("text-teal-400")
                                    ui.label(t("Idioma da interface")).classes("font-bold text-base")

                                async def set_lang(event):
                                    if event.value != service.interface_language():
                                        service.set_interface_language(event.value)
                                        ui.navigate.reload()

                                ui.select(
                                    INTERFACE_LANGUAGES,
                                    value=service.interface_language(),
                                    label=t("Idioma da interface"),
                                    on_change=set_lang,
                                ).props("outlined")

                            with ui.card().classes("studio-card w-full gap-2"):
                                with ui.row().classes("items-center gap-2"):
                                    ui.icon("memory", size="22px").classes("text-teal-400")
                                    ui.label(t("Seu equipamento")).classes("font-bold text-base")
                                ui.label(
                                    hardware["name"]
                                    + (
                                        t(" · {value_0} GB de memória", value_0=hardware["memory"])
                                        if hardware["cuda"]
                                        else t(" · CUDA indisponível")
                                    )
                                ).classes("font-mono text-sm")
                                ui.label(
                                    t(
                                        "F5-TTS, Chatterbox V3 e Qwen3-TTS estão configurados com aceleração CUDA Graph local."
                                    )
                                ).classes("studio-muted text-xs")

                            with ui.card().classes("studio-card w-full gap-3"):
                                with ui.row().classes("items-center gap-2"):
                                    ui.icon("cloud_off", size="22px").classes("text-teal-400")
                                    ui.label(t("Downloads de transcrição e tradução")).classes("font-bold text-base")
                                cache_only = ui.switch(
                                    t("Usar somente modelos já baixados nessas duas ferramentas"),
                                    value=service.read().get("offline", False),
                                )
                                ui.button(
                                    t("Salvar preferência de cache"),
                                    on_click=lambda: action(service.set_offline, cache_only.value),
                                ).props("outline no-caps")

                with ui.tab_panel(tab_models).classes("p-0 pt-4"):
                    with ui.column().classes("w-full gap-4"):
                        render_models_manager(show_hero=False)

                with ui.tab_panel(tab_adv).classes("p-0 pt-4"):
                    with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-2 gap-4"):
                        with ui.card().classes("studio-card gap-3"):
                            with ui.row().classes("items-center gap-2"):
                                ui.icon("spellcheck", size="22px").classes("text-teal-400")
                                ui.label(t("Dicionário de pronúncia")).classes("font-bold text-base")
                            ui.label(
                                t(
                                    "Uma regra por linha. A substituição vale para o texto gerado, mantendo o roteiro original salvo."
                                )
                            ).classes("studio-muted text-xs")
                            pronunciation = ui.textarea(
                                t("Palavra = como ler"),
                                value="\n".join(
                                    f"{key} = {value}"
                                    for key, value in service.read().get("pronunciations", {}).items()
                                ),
                            ).props("outlined rows=5")

                            async def save_pronunciations():
                                try:
                                    await run.io_bound(service.set_pronunciations, pronunciation.value)
                                    ui.notify(
                                        t("Dicionário salvo. Gere novamente os trechos afetados."), type="positive"
                                    )
                                except Exception as error:
                                    ui.notify(t(str(error)), type="negative")

                            ui.button(t("Salvar pronúncias"), icon="save", on_click=save_pronunciations).props(
                                "outline no-caps"
                            )

                        with ui.card().classes("studio-card gap-3"):
                            with ui.row().classes("items-center gap-2"):
                                ui.icon("bolt", size="22px").classes("text-teal-400")
                                ui.label("TensorRT-LLM (experimental)").classes("font-bold text-base")
                            trt_enabled = ui.switch(
                                "Usar servidor TensorRT-LLM nas novas sínteses do F5-TTS original",
                                value=settings.get("tensorrt_enabled", False),
                            )
                            trt_url = ui.input(
                                "Endereço do Triton", value=settings.get("tensorrt_url", "http://localhost:8000")
                            ).props("outlined placeholder=http://localhost:8000")
                            trt_model = ui.input(
                                "Nome do modelo Triton", value=settings.get("tensorrt_model", "f5_tts")
                            ).props("outlined")
                            trt_status = ui.label("").classes("studio-muted text-xs")

                            async def check_trt():
                                try:
                                    await run.io_bound(service.check_tensorrt, trt_url.value)
                                    trt_status.set_text("Triton e modelo prontos.")
                                except Exception as error:
                                    trt_status.set_text(str(error))

                            async def save_trt():
                                try:
                                    await run.io_bound(
                                        service.settings,
                                        device.value,
                                        steps.value,
                                        speed.value,
                                        precision.value,
                                        trt_enabled.value,
                                        trt_url.value,
                                        (trt_model.value or "f5_tts").strip(),
                                    )
                                    ui.notify("Configuração TensorRT salva.", type="positive")
                                except Exception as error:
                                    ui.notify(str(error), type="negative")

                            with ui.row().classes("gap-2"):
                                ui.button("Testar conexão", icon="lan", on_click=check_trt).props("outline no-caps")
                                ui.button("Salvar TensorRT", icon="save", on_click=save_trt).props("unelevated no-caps")


def register_v2_pages(service, *, classic_port=None):
    register_core_pages(
        service,
        shell_factory=lambda svc: make_shell_v2(svc, classic_port=classic_port),
        custom_pages=register_v2_custom_pages,
    )


def main():
    parser = argparse.ArgumentParser(description="F5 Studio — interface moderna de voz, dublagem e vídeo")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--workspace", type=Path, default=None, help="Pasta para vozes, referências e histórico")
    args = parser.parse_args()
    service = StudioService(home=args.workspace)
    register_v2_pages(service, classic_port=None)
    ui.run(
        host="127.0.0.1",
        port=args.port,
        title="F5 Studio",
        reload=False,
        show=not args.no_browser,
        language=service.interface_language(),
        favicon="🎙️",
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
