/**
 * Shared navigation bar and config loader for tweet archive.
 * Include on every page: <script src="nav.js?v=3"></script>
 *
 * Fetches /api/config and exposes window.__archive_config.
 * Renders nav bar, sets document.title, handles curator mode.
 */

(function() {
  const NAV_HEIGHT = 48;
  window.NAV_HEIGHT = NAV_HEIGHT;

  // Determine current page from pathname
  const path = window.location.pathname;
  const page = path.split('/').pop().replace('.html', '') || 'index';

  const navLinks = [
    { id: 'timeline', label: 'Timeline', href: 'timeline.html' },
    { id: 'concepts', label: 'Concepts', href: 'concepts.html' },
    { id: 'search', label: 'Search', href: 'search.html' },
    { id: 'genesis', label: 'Genesis', href: 'genesis.html' },
  ];

  // Inject styles
  const style = document.createElement('style');
  style.textContent = `
    #site-nav {
      position: fixed;
      top: 0;
      left: 0;
      right: 0;
      height: ${NAV_HEIGHT}px;
      background: rgba(10, 10, 20, 0.95);
      border-bottom: 1px solid #333;
      display: flex;
      align-items: center;
      padding: 0 20px;
      z-index: 1000;
      font-family: 'SF Mono', 'Fira Code', monospace;
    }
    #site-nav .nav-title {
      color: #7eb8da;
      font-size: 14px;
      font-weight: 500;
      text-decoration: none;
      margin-right: 32px;
      white-space: nowrap;
    }
    #site-nav .nav-title:hover {
      color: #a0d0f0;
      text-decoration: none;
    }
    #site-nav .nav-links {
      display: flex;
      gap: 4px;
    }
    #site-nav .nav-link {
      color: #888;
      text-decoration: none;
      font-size: 12px;
      padding: 6px 14px;
      border-radius: 4px;
      border: 1px solid transparent;
      transition: color 0.15s, border-color 0.15s;
    }
    #site-nav .nav-link:hover {
      color: #ccc;
      border-color: #555;
      text-decoration: none;
    }
    #site-nav .nav-link.active {
      color: #7eb8da;
      border-color: #7eb8da;
      background: rgba(126, 184, 218, 0.1);
    }
    #site-nav .nav-spacer {
      flex: 1;
    }
    #site-nav .nav-filters {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 11px;
      color: #555;
    }
  `;
  document.head.appendChild(style);

  // Build nav HTML
  const nav = document.createElement('nav');
  nav.id = 'site-nav';

  let linksHtml = '';
  navLinks.forEach(link => {
    const isActive = page === link.id;
    linksHtml += `<a href="${link.href}" class="nav-link${isActive ? ' active' : ''}">${link.label}</a>`;
  });

  nav.innerHTML = `
    <a href="index.html" class="nav-title" id="nav-archive-title">archive</a>
    <div class="nav-links">${linksHtml}</div>
    <div class="nav-spacer"></div>
    <div class="nav-filters" id="nav-filters"></div>
  `;

  // Insert at top of body
  if (document.body.firstChild) {
    document.body.insertBefore(nav, document.body.firstChild);
  } else {
    document.body.appendChild(nav);
  }

  // === Load Config ===
  fetch('/api/config')
    .then(r => r.json())
    .then(function(cfg) {
      window.__archive_config = cfg;

      // Update nav title
      const titleEl = document.getElementById('nav-archive-title');
      if (titleEl) titleEl.textContent = cfg.archive.name;

      // Update page title (preserve page-specific prefix)
      const pagePrefix = {
        timeline: 'Timeline', concepts: 'Concepts', search: 'Search',
        genesis: 'Genesis', models: 'Models', embeddings: 'Embeddings',
        usage: 'Usage', tweet: null, index: null
      }[page];
      if (pagePrefix) {
        document.title = pagePrefix + ' - ' + cfg.archive.name;
      } else if (page === 'index') {
        document.title = cfg.archive.name;
      }
      // tweet.html sets its own title dynamically

      window.dispatchEvent(new CustomEvent('config-ready', { detail: cfg }));
    })
    .catch(function() {
      // Offline or no server — use defaults
      window.__archive_config = { account: {}, archive: { name: 'archive' } };
    });

  // === Curator Mode ===
  (function initCurator() {
    const params = new URLSearchParams(window.location.search);
    const curatorParam = params.get('curator');

    if (curatorParam) {
      localStorage.setItem('archive_curator_key', curatorParam);
      params.delete('curator');
      const newSearch = params.toString();
      const newUrl = window.location.pathname + (newSearch ? '?' + newSearch : '') + window.location.hash;
      window.history.replaceState({}, '', newUrl);
    }

    const storedKey = localStorage.getItem('archive_curator_key');
    if (storedKey) {
      fetch('/api/curator/check', {
        headers: { 'X-Curator-Key': storedKey }
      })
      .then(r => r.json())
      .then(data => {
        if (data.curator) {
          window.__archive_curator = { active: true, key: storedKey };
          document.body.classList.add('curator-mode');
          const filters = document.getElementById('nav-filters');
          if (filters) {
            filters.innerHTML = '<span style="color:#dab87e;font-size:11px;cursor:pointer;" title="Curator mode active. Click to deactivate." id="curator-badge">&#9998; curator</span>';
            document.getElementById('curator-badge').addEventListener('click', function() {
              if (confirm('Deactivate curator mode?')) {
                localStorage.removeItem('archive_curator_key');
                window.__archive_curator = null;
                document.body.classList.remove('curator-mode');
                window.location.reload();
              }
            });
          }
          window.dispatchEvent(new CustomEvent('curator-ready', { detail: { key: storedKey } }));
        } else {
          localStorage.removeItem('archive_curator_key');
        }
      })
      .catch(function() {});
    }
  })();
})();
