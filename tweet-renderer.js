/**
 * Shared tweet rendering module for tweet archive
 *
 * Usage:
 *   import { renderTweet, renderTweetCard, openImageModal, closeImageModal } from './tweet-renderer.js';
 *
 *   const html = renderTweet(tweet, {
 *     compact: false,
 *     showAvatar: true,
 *     showImages: true,
 *     showConcepts: true,
 *     showFooter: true,
 *     isCurrent: false,
 *     connectionType: null,
 *     similarity: null,
 *     currentConcept: null,
 *     onConceptClick: (name) => {},
 *     onTweetClick: (id) => {},
 *     onImageClick: (src) => {}
 *   });
 */

// === Curator mode ===
let _curatorMode = false;
let _curatorKey = null;

export function setCuratorMode(enabled, key) {
  _curatorMode = enabled;
  _curatorKey = key;
}

export function isCuratorMode() {
  return _curatorMode;
}

export async function removeCuratorTag(tweetId, conceptName, tagType, buttonEl) {
  if (!_curatorMode || !_curatorKey) return;

  const tagEl = buttonEl.closest('.concept-tag');
  if (tagEl) tagEl.style.opacity = '0.3';

  try {
    const resp = await fetch('/api/curator/edit', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Curator-Key': _curatorKey
      },
      body: JSON.stringify({
        tweet_id: tweetId,
        concept_name: conceptName,
        type: tagType
      })
    });
    const data = await resp.json();
    if (data.ok) {
      if (tagEl) tagEl.remove();
    } else {
      if (tagEl) tagEl.style.opacity = '1';
      console.error('Curator edit failed:', data.error);
    }
  } catch (err) {
    if (tagEl) tagEl.style.opacity = '1';
    console.error('Curator edit request failed:', err);
  }
}

// Archive config helpers
function _archiveConfig() {
  return window.__archive_config || { account: {}, archive: {} };
}

function _isMainAuthor(author) {
  const username = _archiveConfig().account.username;
  return !author || (username && author === username);
}

// Escape HTML entities
export function escapeHtml(text) {
  if (!text) return '';
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

// Decode HTML entities (for Twitter API text that's already encoded)
export function decodeHtmlEntities(text) {
  if (!text) return '';
  const textarea = document.createElement('textarea');
  textarea.innerHTML = text;
  return textarea.value;
}

// Format date - short version (Jan 15 or Jan 15, 2024)
export function formatDateShort(timestamp) {
  if (!timestamp) return '';
  const d = new Date(timestamp);
  const now = new Date();
  const sameYear = d.getFullYear() === now.getFullYear();

  if (sameYear) {
    return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
  } else {
    return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
  }
}

// Format date - YYYY-MM-DD
export function formatDateISO(timestamp) {
  if (!timestamp) return '';
  return (timestamp || '').slice(0, 10);
}

// Image modal state
let modalElement = null;

export function initImageModal() {
  if (modalElement) return modalElement;

  modalElement = document.createElement('div');
  modalElement.className = 'tweet-image-modal';
  modalElement.innerHTML = '<img src="" alt="Full size image">';
  modalElement.onclick = closeImageModal;
  document.body.appendChild(modalElement);

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeImageModal();
  });

  return modalElement;
}

export function openImageModal(src) {
  const modal = initImageModal();
  modal.querySelector('img').src = src;
  modal.classList.add('open');
}

export function closeImageModal() {
  if (modalElement) {
    modalElement.classList.remove('open');
  }
}

/**
 * Render a tweet card
 * @param {Object} tweet - Tweet data
 * @param {Object} options - Rendering options
 * @returns {string} HTML string
 */
export function renderTweet(tweet, options = {}) {
  const {
    compact = false,
    showAvatar = true,
    showImages = true,
    showConcepts = true,
    showFooter = true,
    showTranscriptions = true,
    isCurrent = false,
    isDimmed = false,
    connectionType = null,
    similarity = null,
    currentConcept = null,
    isGrid = false,
    nestedContent = ''  // HTML to insert inside the tweet (e.g., quoted tweet)
  } = options;

  // Current tweet shows full text, otherwise use defaults
  const maxTextLength = options.maxTextLength ?? (isCurrent ? Infinity : (compact ? 300 : 600));

  // Build class list
  const classes = ['tweet-card'];
  if (compact) classes.push('compact');
  if (isCurrent) classes.push('current');
  if (isDimmed) classes.push('dimmed');
  if (tweet.is_rt) classes.push('is-retweet');

  // Retweet indicator
  const rtIndicator = tweet.is_rt
    ? `<div class="retweet-indicator">↻ Retweet</div>`
    : '';

  // Connection badge
  const connectionBadge = connectionType
    ? `<span class="connection-badge ${connectionType}">${connectionType}</span>`
    : '';

  // Similarity badge
  const similarityBadge = similarity
    ? `<span class="similarity">${(similarity * 100).toFixed(0)}% match</span>`
    : '';

  // Header (avatar + author or simple meta line)
  let headerHtml = '';
  const dateStr = formatDateShort(tweet.timestamp);

  if (showAvatar && !compact) {
    headerHtml = `
      <div class="tweet-header">
        <div class="tweet-avatar">${_isMainAuthor(tweet.author) ? `<img src="/images/${_archiveConfig().account.avatar_filename || 'avatar.jpg'}" alt="" style="width:100%;height:100%;border-radius:50%;object-fit:cover">` : 'ψ'}</div>
        <div class="tweet-author">
          <span class="tweet-name">${_isMainAuthor(tweet.author) ? (_archiveConfig().account.display_name || tweet.author) : tweet.author}</span>
          <span class="tweet-handle">@${tweet.author || _archiveConfig().account.username || 'unknown'}</span>
        </div>
        <div class="tweet-meta">
          <span class="tweet-date">· ${dateStr}</span>
          ${connectionBadge}
          ${similarityBadge}
        </div>
      </div>
    `;
  } else {
    // Simple meta line for compact view
    const favHtml = tweet.favorite_count ? `<span class="fav">♥ ${tweet.favorite_count}</span>` : '';
    const mediaIcon = tweet.has_media || (tweet.images && tweet.images.length) || (tweet.media_urls && tweet.media_urls.length) ? '📷' : '';
    const noteIcon = tweet.is_note ? '📝' : '';

    headerHtml = `
      <div class="tweet-meta-line">
        <span>${formatDateISO(tweet.timestamp)}</span>
        ${favHtml}
        ${mediaIcon ? `<span>${mediaIcon}</span>` : ''}
        ${noteIcon ? `<span>${noteIcon}</span>` : ''}
        ${similarityBadge}
        ${connectionBadge}
      </div>
    `;
  }

  // Text content
  const textContent = decodeHtmlEntities(tweet.text || '');
  const needsTruncation = textContent.length > maxTextLength;
  const displayText = needsTruncation ? textContent.slice(0, maxTextLength) + '...' : textContent;
  const textClass = isGrid && needsTruncation ? 'tweet-text truncated' : 'tweet-text';
  const showMoreHtml = isGrid && needsTruncation
    ? `<div class="show-more" data-action="view-tweet" data-tweet-id="${tweet.id}">Show more</div>`
    : '';

  // Images
  let imagesHtml = '';
  if (showImages) {
    let imageSources = tweet.images || tweet.media_urls || [];

    // Also extract from transcriptions if no explicit images array
    if (imageSources.length === 0 && tweet.transcriptions) {
      imageSources = tweet.transcriptions
        .map(t => t.image_path)
        .filter(p => p && !p.includes('_thumb.'))  // Exclude video thumbnails
        .map(p => {
          // Convert absolute paths to relative
          if (p.includes('/images/')) {
            return 'images/' + p.split('/images/').pop();
          }
          return p;
        });
    }

    if (imageSources.length > 0) {
      const multiClass = imageSources.length > 1 ? 'multi' : 'single';
      imagesHtml = `
        <div class="tweet-images ${multiClass}">
          ${imageSources.map(src =>
            `<img src="${escapeHtml(src)}" alt="Tweet image" data-action="open-image" data-src="${escapeHtml(src)}" loading="lazy">`
          ).join('')}
        </div>
      `;
    }

    // Videos (show thumbnails with play icon)
    const videos = tweet.videos || [];
    if (videos.length > 0) {
      const videoMultiClass = videos.length > 1 ? 'multi' : 'single';
      imagesHtml += `
        <div class="tweet-images tweet-videos ${videoMultiClass}">
          ${videos.map(v =>
            `<div class="video-thumb-container" data-action="open-image" data-src="${escapeHtml(v.thumbnail)}">
              <img src="${escapeHtml(v.thumbnail)}" alt="Video thumbnail" loading="lazy">
              <div class="video-play-icon">▶</div>
            </div>`
          ).join('')}
        </div>
      `;
    }
  }

  // Transcriptions
  let transcriptionsHtml = '';
  if (showTranscriptions && tweet.transcriptions && tweet.transcriptions.length > 0) {
    const transcriptions = tweet.transcriptions.map(t =>
      typeof t === 'string' ? t : (t.transcription || '')
    ).filter(t => t);

    if (transcriptions.length > 0) {
      transcriptionsHtml = transcriptions.map(t =>
        `<div class="tweet-transcription">${compact ? '[image] ' : ''}${escapeHtml(t.slice(0, compact ? 200 : 500))}</div>`
      ).join('');
    }
  }

  // Concepts + model tags
  let conceptsHtml = '';
  if (showConcepts) {
    const concepts = tweet.concepts || [];
    const models = tweet.models || [];
    // Handle both array of strings and array of objects
    const conceptNames = concepts.map(c => typeof c === 'string' ? c : c.name).filter(c => c);
    const modelNames = models.map(m => typeof m === 'string' ? m : m.name).filter(m => m);

    if (conceptNames.length > 0 || modelNames.length > 0) {
      const removeBtn = (tweetId, name, type) => _curatorMode
        ? `<span class="tag-remove" data-action="remove-tag" data-tweet-id="${tweetId}" data-concept="${escapeHtml(name)}" data-tag-type="${type}" title="Remove tag">\u00d7</span>`
        : '';
      conceptsHtml = `
        <div class="tweet-concepts">
          ${modelNames.map(name =>
            `<span class="concept-tag model-tag" data-action="open-model" data-concept="${escapeHtml(name)}">${escapeHtml(name)}${removeBtn(tweet.id, name, 'model')}</span>`
          ).join('')}
          ${conceptNames.map(name => {
            const isCurrent = currentConcept && name === currentConcept;
            return `<span class="concept-tag${isCurrent ? ' current' : ''}" data-action="open-concept" data-concept="${escapeHtml(name)}">${escapeHtml(name)}${removeBtn(tweet.id, name, 'concept')}</span>`;
          }).join('')}
        </div>
      `;
    }
  }

  // Footer
  let footerHtml = '';
  if (showFooter && !compact) {
    const favHtml = tweet.favorite_count ? `<span class="tweet-fav">♥ ${tweet.favorite_count}</span>` : '';
    footerHtml = `
      <div class="tweet-footer">
        ${favHtml}
        <a class="tweet-link" href="https://x.com/${tweet.author || _archiveConfig().account.username || 'unknown'}/status/${tweet.id}" target="_blank" data-action="external">
          View on X ↗
        </a>
      </div>
    `;
  }

  return `
    <div class="${classes.join(' ')}" data-tweet-id="${tweet.id}" data-action="view-tweet">
      ${rtIndicator}
      ${headerHtml}
      <div class="${textClass}">${escapeHtml(displayText)}</div>
      ${showMoreHtml}
      ${imagesHtml}
      ${transcriptionsHtml}
      ${nestedContent}
      ${conceptsHtml}
      ${footerHtml}
    </div>
  `;
}

/**
 * Render a nested quoted tweet block
 * @param {Object} quotedTweet - Quoted tweet data
 * @returns {string} HTML string (empty if no tweet)
 */
export function renderQuotedTweetNested(quotedTweet) {
  if (!quotedTweet) return '';
  return `<div class="quoted-tweet-nested">${renderTweet(quotedTweet, {
    compact: false,
    showAvatar: true,
    showImages: true,
    showConcepts: false,
    showFooter: false,
    showTranscriptions: false
  })}</div>`;
}

/**
 * Create a tweet card element with event handlers
 * @param {Object} tweet - Tweet data
 * @param {Object} options - Rendering options plus callbacks
 * @returns {HTMLElement} DOM element
 */
export function renderTweetCard(tweet, options = {}) {
  const {
    onTweetClick = null,
    onConceptClick = null,
    onImageClick = null,
    ...renderOptions
  } = options;

  const div = document.createElement('div');
  div.innerHTML = renderTweet(tweet, renderOptions);
  const card = div.firstElementChild;

  // Set up event delegation
  card.addEventListener('click', (e) => {
    const target = e.target;
    const action = target.dataset.action || target.closest('[data-action]')?.dataset.action;

    // Don't navigate if user is selecting text
    const selection = window.getSelection();
    if (selection && selection.toString().length > 0) return;

    if (action === 'external') {
      // Let the link handle it
      return;
    }

    if (action === 'open-image') {
      e.stopPropagation();
      const src = target.dataset.src;
      if (onImageClick) {
        onImageClick(src);
      } else {
        openImageModal(src);
      }
      return;
    }

    if (action === 'open-concept') {
      e.stopPropagation();
      const concept = target.dataset.concept;
      if (onConceptClick) {
        onConceptClick(concept);
      }
      return;
    }

    // Default: view tweet
    if (onTweetClick) {
      onTweetClick(tweet.id);
    }
  });

  return card;
}

/**
 * Render multiple tweets
 * @param {Array} tweets - Array of tweet data
 * @param {Object} options - Rendering options
 * @returns {string} HTML string
 */
export function renderTweets(tweets, options = {}) {
  const { useGrid = false, ...tweetOptions } = options;
  const containerClass = useGrid ? 'tweet-grid' : '';

  return `
    <div class="${containerClass}">
      ${tweets.map(t => renderTweet(t, { ...tweetOptions, isGrid: useGrid })).join('')}
    </div>
  `;
}
