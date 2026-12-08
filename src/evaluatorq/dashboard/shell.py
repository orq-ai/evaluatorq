"""Dashboard HTML shell: ORQ-branded sidebar layout.

``page(title, body_html, *, active_surface, active_nav, actions_html)`` wraps
rendered body content in the shared dashboard chrome — a left sidebar (brand +
nav) and a main column (topbar + content), matching the v1 design's
``Shell.jsx``.

The CSS layers, in cascade order, are:

1. ``load_css()`` (``common.reports``) — brand tokens + report-body styles, so
   embedded report fragments look identical to their standalone exports.
2. ``EDITORIAL_CSS`` (``theme``) — the v1 editorial skin tokens for the chrome.
3. ``DASHBOARD_CSS`` (``styles``) — the shell / landing / run-list rules that
   consume those tokens.
"""

from __future__ import annotations

import base64
import functools
import hashlib
from pathlib import Path

from evaluatorq.common.reports import esc, load_css
from evaluatorq.dashboard.styles import DASHBOARD_CSS
from evaluatorq.dashboard.theme import EDITORIAL_CSS
from evaluatorq.dashboard.view import EXPERIMENT_ICON_PATH, PAIRWISE_ICON_PATH, SURFACE_LABELS, head_assets
from evaluatorq.trace_finder.settings import load_settings


@functools.cache
def dashboard_css() -> str:
    """The three CSS layers above as one stylesheet, served at ``dashboard_css_href()``."""
    return f'{load_css()}\n{EDITORIAL_CSS}\n{DASHBOARD_CSS}\n'


@functools.cache
def dashboard_css_version() -> str:
    """Content hash of ``dashboard_css()``; the ``v`` query value that marks a URL as safe to cache forever."""
    return hashlib.sha256(dashboard_css().encode()).hexdigest()[:12]


def dashboard_css_href() -> str:
    """Content-hashed URL, so the browser caches the ~500KB sheet once instead of every page inlining it."""
    return f'/static/dashboard.css?v={dashboard_css_version()}'


# Sidebar collapse: runs at body-top so the class lands on <html> before the
# sidebar paints (no flash). State persists in localStorage across the full-page
# navigations between reports. ponytail: inline over a /static file so it works
# in tests and static exports too.
_SIDEBAR_TOGGLE_SCRIPT = (
    '<script>'
    "(function(){try{if(localStorage.getItem('eq-sidebar-collapsed')==='1')"
    "document.documentElement.classList.add('sidebar-collapsed');"
    "const w=localStorage.getItem('eq-sidebar-width');"
    "if(w)document.documentElement.style.setProperty('--sidebar-w',w+'px');}catch(e){}})();"
    # Sidebar resize: drag the right-edge handle, arrow keys step it, double-click resets.
    'function eqSidebarWidth(w){w=Math.max(180,Math.min(400,Math.round(w)));'
    "document.documentElement.style.setProperty('--sidebar-w',w+'px');"
    "try{localStorage.setItem('eq-sidebar-width',String(w));}catch(e){}}"
    'function eqSidebarDrag(e){if(e.button!==0)return;e.preventDefault();'
    "const root=document.documentElement,x0=document.querySelector('.app-sidebar').getBoundingClientRect().left;"
    "root.classList.add('sidebar-resizing');"
    'function mv(ev){eqSidebarWidth(ev.clientX-x0);}'
    "function up(){document.removeEventListener('pointermove',mv);document.removeEventListener('pointerup',up);"
    "root.classList.remove('sidebar-resizing');}"
    "document.addEventListener('pointermove',mv);document.addEventListener('pointerup',up);}"
    "function eqSidebarKey(e){const d=e.key==='ArrowLeft'?-16:e.key==='ArrowRight'?16:0;if(!d)return;"
    "e.preventDefault();eqSidebarWidth(document.querySelector('.app-sidebar').offsetWidth+d);}"
    'function eqToggleSidebar(){'
    "const c=document.documentElement.classList.toggle('sidebar-collapsed');"
    "try{localStorage.setItem('eq-sidebar-collapsed',c?'1':'0');}catch(e){}}"
    "document.addEventListener('keydown',function(e){"
    "if((e.metaKey||e.ctrlKey)&&!e.shiftKey&&!e.altKey&&e.key.toLowerCase()==='b')"
    '{e.preventDefault();eqToggleSidebar();}});'
    'function eqFinderTab(el,id){'
    "const root=el.closest('.rt-drawer');if(!root)return;"
    "root.querySelectorAll('.fd-tabs [data-panel]').forEach(function(tab){tab.classList.toggle('on',tab===el);});"
    "let panels=root.querySelectorAll('.fd-technical .fd-panel');if(!panels.length)panels=root.querySelectorAll('.fd-panel');"
    'panels.forEach(function(panel){panel.hidden=panel.id!==id;});}'
    'function eqFinderTraceTab(el,id){'
    "const root=el.closest('.fd-traces');if(!root)return;"
    "root.querySelectorAll('.fd-tabs button').forEach(function(tab){tab.classList.toggle('on',tab===el);});"
    "root.querySelectorAll(':scope > .fd-panel').forEach(function(panel){panel.hidden=panel.id!==id;});}"
    # Non-Mac shows "Ctrl B" instead of the ⌘B glyph on the hotkey hint.
    'if(!/Mac|iPhone|iPad/.test(navigator.platform)){'
    "document.addEventListener('DOMContentLoaded',function(){"
    "document.querySelectorAll('.sidebar-toggle-kbd').forEach("
    "function(k){k.textContent='Ctrl B';});});}"
    '</script>\n'
)

_AUTH_TOAST_SCRIPT = (
    '<script>'
    "document.addEventListener('DOMContentLoaded',function(){"
    "fetch('/auth/status',{credentials:'same-origin'}).then(function(r){return r.json();}).then(function(s){"
    "if(s.status==='action'){document.querySelectorAll('.nav-item[data-needs-orq]').forEach(function(a){"
    "a.classList.add('nav-item-needs-auth');a.title=s.message;});}"
    "if(s.status==='valid')return;"
    "const id='eq-auth-toast:'+s.method+':'+s.status+':'+s.message;"
    "try{if(sessionStorage.getItem(id))return;sessionStorage.setItem(id,'1');}catch(e){}"
    "const toast=document.getElementById('eq-auth-toast');if(!toast)return;"
    "toast.querySelector('.eq-auth-toast-message').textContent=s.message;"
    "toast.hidden=false;toast.classList.toggle('is-warning',s.status==='unavailable');"
    'const close=function(){toast.hidden=true};'
    "toast.querySelector('button').addEventListener('click',close,{once:true});"
    'setTimeout(close,12000);'
    '}).catch(function(){});});'
    '</script>'
)

# The v1 brand mark (orq ink-nodes logomark), vendored from the design system.
# Inlined rather than served via /static/ so it renders in tests and exports too.
_MARK_PATH = Path(__file__).parent / 'static' / 'orq-mark.svg'
_mark_cache: str | None = None


def _load_mark() -> str:
    global _mark_cache
    if _mark_cache is None:
        try:
            _mark_cache = _MARK_PATH.read_text(encoding='utf-8')
        except OSError:
            _mark_cache = ''
    return _mark_cache


# Green orq favicon, inlined as a base64 data-URI <link> so it works live, in
# tests, and in static exports without depending on the /static/ route.
_FAVICON_PATH = Path(__file__).parent / 'static' / 'orq-favicon.svg'
_favicon_cache: str | None = None
FIND_ICON = '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/><circle cx="11" cy="11" r="2"/>'
TRACE_ICON = '<path d="M3 12h3l3-8 6 16 3-8h3"/>'
COMPRESSION_ICON = '<path d="m4 4 5 5M4 9h5V4"/><path d="m20 20-5-5m5 0h-5v5"/>'


def _favicon_link() -> str:
    global _favicon_cache
    if _favicon_cache is None:
        try:
            svg = _FAVICON_PATH.read_bytes()
            b64 = base64.b64encode(svg).decode('ascii')
            _favicon_cache = f'<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,{b64}">\n'
        except OSError:
            _favicon_cache = ''
    return _favicon_cache


# Sidebar nav: (key, label, href, inline-SVG icon path data).  Keys match the
# ``active_nav`` resolution below; hrefs reuse the existing index routes so the
# run lists stay at ``/?surface=…``.
_NAV: list[tuple[str, str, str, str]] = [
    (
        'dashboard',
        'Dashboard',
        '/',
        (
            '<rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/>'
            '<rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/>'
        ),
    ),
    (
        'redteam',
        SURFACE_LABELS['redteam'],
        '/?surface=redteam',
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    ),
    (
        'sim',
        SURFACE_LABELS['sim'],
        '/?surface=sim',
        '<path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/>',
    ),
    (
        'pairwise',
        SURFACE_LABELS['pairwise'],
        '/?surface=pairwise',
        PAIRWISE_ICON_PATH,
    ),
    (
        'experiment',
        SURFACE_LABELS['experiment'],
        '/?surface=experiment',
        EXPERIMENT_ICON_PATH,
    ),
    (
        'find',
        'Trace search',
        '/find',
        FIND_ICON,
    ),
    (
        'traces',
        'Traces',
        '/traces',
        TRACE_ICON,
    ),
    ('insights', 'Insights', '/insights', '<path d="M3 3v18h18"/><path d="m7 14 4-4 4 4 6-7"/>'),
    (
        'models',
        'Pareto Frontier',
        '/models',
        (
            '<circle cx="6" cy="17" r="2"/><circle cx="11" cy="10" r="2"/><circle cx="18" cy="6" r="2"/>'
            '<path d="M4 20h16"/><path d="M4 20V4"/>'
        ),
    ),
    (
        'settings',
        'Settings',
        '/settings',
        '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>',
    ),
]


# Nav items that read Orq data. The auth toast script greys them out when the
# selected credential needs action (missing, or rejected by Orq); the page itself
# still opens and says why.
NAV_NEEDS_ORQ: frozenset[str] = frozenset({'models'})


def icon(path_data: str, *, cls: str = 'nav-icon', size: int = 16) -> str:
    return (
        f'<svg class="{cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'{path_data}</svg>'
    )


def _sidebar_html(active_nav: str, *, compression_inspector_enabled: bool) -> str:
    # The v1 brand lockup is the orq mark (not the full wordmark) + the
    # "evaluatorq" wordmark with an orange "q".
    mark = _load_mark()
    logo_html = f'<span class="nav-mark">{mark}</span>' if mark else ''
    items: list[str] = []
    for key, label, href, icon_path in _NAV:
        if key == 'settings' and compression_inspector_enabled:
            inspector_active = ' active' if active_nav == 'compression-inspector' else ''
            items.append(
                f'<a class="nav-item{inspector_active}" href="/compression-inspector">'
                f'{icon(COMPRESSION_ICON)}<span>Compression inspector</span></a>'
            )
        active = ' active' if key == active_nav else ''
        needs_orq = ' data-needs-orq="1"' if key in NAV_NEEDS_ORQ else ''
        items.append(
            f'<a class="nav-item{active}" href="{href}"{needs_orq}>{icon(icon_path)}<span>{esc(label)}</span></a>'
        )
    return (
        '<aside class="app-sidebar">'
        f'<a class="app-brand" href="/">{logo_html}'
        '<span class="brand-name">evaluator<span class="brand-q">q</span></span></a>'
        f'<nav class="app-nav" aria-label="Primary">{"".join(items)}</nav>'
        '<button class="sidebar-toggle" type="button" aria-label="Toggle sidebar"'
        ' onclick="eqToggleSidebar()">'
        '<svg class="nav-icon" width="16" height="16" viewBox="0 0 24 24" fill="none"'
        ' stroke="currentColor" stroke-width="2" stroke-linecap="round"'
        ' stroke-linejoin="round"><polyline points="15 18 9 12 15 6"/></svg>'
        '<span>Collapse</span>'
        '<kbd class="sidebar-toggle-kbd">⌘ B</kbd></button>'
        '<div class="sidebar-resizer" role="separator" aria-orientation="vertical" aria-label="Resize sidebar"'
        ' title="Drag to resize, double-click to reset" tabindex="0" onpointerdown="eqSidebarDrag(event)"'
        ' onkeydown="eqSidebarKey(event)" ondblclick="eqSidebarWidth(232)"></div>'
        '</aside>'
    )


def current_sidebar_html(active_nav: str) -> str:
    """Render the sidebar for the saved settings, for pages that change them in place."""
    return _sidebar_html(active_nav, compression_inspector_enabled=load_settings().compression_inspector_enabled)


def _resolve_nav(active_surface: str | None, active_nav: str | None) -> str:
    if active_nav:
        return active_nav
    if active_surface in ('redteam', 'sim', 'pairwise', 'experiment'):
        return active_surface
    return 'dashboard'


WORKSPACE_PENDING_ROUTE = '/orq-workspace/pending'


def _workspace_slug_poller() -> str:
    """Reload a report page once a background workspace lookup lands, so its trace links appear."""
    from evaluatorq.dashboard.orq_workspace import resolve_slug, slug_lookup_pending

    if resolve_slug() is not None or not slug_lookup_pending():
        return ''
    return f'<div hidden hx-get="{WORKSPACE_PENDING_ROUTE}" hx-trigger="every 2s" hx-swap="none"></div>\n'


def page(
    title: str,
    body_html: str,
    *,
    active_surface: str | None = None,
    active_nav: str | None = None,
    actions_html: str = '',
    back_html: str = '',
    body_class: str = '',
    head_html: str = '',
    topbar: bool = True,
) -> str:
    """Render a complete HTML page in the dashboard sidebar shell.

    Args:
        title: ``<title>`` text and the topbar heading.
        body_html: Pre-rendered HTML fragment for the ``<main>`` body.
        active_surface: Surface key (``'redteam'`` | ``'sim'`` | ``'pairwise'``)
            for the report view, used to highlight the matching nav item.
        active_nav: Explicit nav key (``'dashboard'`` | ``'redteam'`` | ``'sim'``
            | ``'pairwise'`` | ``'settings'``) overriding the surface-derived
            default.
        actions_html: Optional pre-rendered HTML for the topbar action area
            (e.g. export buttons on a report view).
        back_html: Optional pre-rendered topbar lead replacing the title.
        body_class: Extra class appended to ``eq-dashboard`` on ``<body>``.
        head_html: Trusted markup placed after the shared head assets.
        topbar: ``False`` omits the ``<header class="app-topbar">`` bar.

    Returns:
        A complete HTML document string starting with ``<!DOCTYPE html>``.
    """
    css_link = f'<link rel="stylesheet" href="{dashboard_css_href()}">\n'
    nav_key = _resolve_nav(active_surface, active_nav)
    sidebar = _sidebar_html(nav_key, compression_inspector_enabled=load_settings().compression_inspector_enabled)
    scripts = ''.join(str(a) for a in head_assets(charts='data-vega-for' in body_html))
    # On report pages the run name is the hero H1, so the topbar carries the
    # back link instead of repeating the title.
    topbar_lead = back_html or f'<h1 class="app-title">{esc(title)}</h1>'
    topbar_html = (
        f'<header class="app-topbar">\n{topbar_lead}\n<div class="app-actions">{actions_html}</div>\n</header>\n'
        if topbar
        else ''
    )
    body_classes = f'eq-dashboard {body_class}'.strip()
    slug_poller = _workspace_slug_poller() if active_surface else ''

    return (
        '<!DOCTYPE html>\n'
        '<html lang="en">\n'
        '<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'{_favicon_link()}'
        f'<title>{esc(title)} | evaluatorq</title>\n'
        f'{css_link}'
        f'{scripts}\n'
        f'{head_html}'
        '</head>\n'
        f'<body class="{body_classes}">\n'
        f'{_SIDEBAR_TOGGLE_SCRIPT}'
        f'{_AUTH_TOAST_SCRIPT}'
        f'{slug_poller}'
        '<div class="app-shell">\n'
        f'{sidebar}\n'
        '<div class="app-main">\n'
        f'{topbar_html}'
        '<main class="app-content">\n'
        f'{body_html}\n'
        '</main>\n'
        '</div>\n'
        '</div>\n'
        '<div id="eq-auth-toast" class="eq-auth-toast" role="status" hidden>'
        '<span class="eq-auth-toast-message"></span>'
        '<a href="/settings">Settings</a>'
        '<button type="button" aria-label="Dismiss authentication notice">&times;</button>'
        '</div>\n'
        '</body>\n'
        '</html>\n'
    )
