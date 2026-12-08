/**
 * SY-DERA Unified Authentication and Session Manager
 * Provides centralized token management, session persistence,
 * Remember-Me handling, safe API requests, and preference syncing.
 */
(function(window) {
  'use strict';

  const STORAGE_KEYS = {
    TOKEN: 'sydera_token',
    NAME: 'syderaName',
    EMAIL: 'syderaEmail',
    USER: 'syderaUser',
    REMEMBER: 'sydera_remember',
    THEME: 'syderaTheme'
  };

  function getApiBase() {
    return (window.SY_DERA_API_BASE || 'https://sy-dera.onrender.com').replace(/\/+$/, '');
  }

  function cleanString(val) {
    if (!val || val === 'null' || val === 'undefined') return null;
    const str = String(val).trim();
    return str.length > 0 ? str : null;
  }

  function isRememberMe() {
    try {
      return localStorage.getItem(STORAGE_KEYS.REMEMBER) === 'true';
    } catch (_) {
      return false;
    }
  }

  function getToken() {
    let token = null;
    try {
      token = cleanString(sessionStorage.getItem(STORAGE_KEYS.TOKEN));
    } catch (_) {}

    if (!token) {
      try {
        const localToken = cleanString(localStorage.getItem(STORAGE_KEYS.TOKEN));
        if (localToken) {
          token = localToken;
          // Sync into session storage for consistent tab usage
          try {
            sessionStorage.setItem(STORAGE_KEYS.TOKEN, localToken);
            const name = localStorage.getItem(STORAGE_KEYS.NAME);
            const email = localStorage.getItem(STORAGE_KEYS.EMAIL);
            const user = localStorage.getItem(STORAGE_KEYS.USER);
            if (name) sessionStorage.setItem(STORAGE_KEYS.NAME, name);
            if (email) sessionStorage.setItem(STORAGE_KEYS.EMAIL, email);
            if (user) sessionStorage.setItem(STORAGE_KEYS.USER, user);
          } catch (_) {}
        }
      } catch (_) {}
    }
    return token;
  }

  function getUser() {
    let raw = null;
    try {
      raw = sessionStorage.getItem(STORAGE_KEYS.USER) || localStorage.getItem(STORAGE_KEYS.USER);
    } catch (_) {}

    if (raw) {
      try {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === 'object') return parsed;
      } catch (_) {}
    }

    const name = cleanString(sessionStorage.getItem(STORAGE_KEYS.NAME) || localStorage.getItem(STORAGE_KEYS.NAME));
    const email = cleanString(sessionStorage.getItem(STORAGE_KEYS.EMAIL) || localStorage.getItem(STORAGE_KEYS.EMAIL));
    if (name || email) {
      return { full_name: name, email: email };
    }
    return null;
  }

  function setSession(token, user, rememberMe) {
    if (!token) {
      clearSession();
      return;
    }

    const cleanToken = String(token).trim();
    const userData = (user && typeof user === 'object') ? user : {};
    const userEmail = cleanString(userData.email) || '';
    const userName = cleanString(userData.full_name || userData.name || (userEmail ? userEmail.split('@')[0] : 'User'));
    const userJson = JSON.stringify({
      ...userData,
      full_name: userName,
      email: userEmail
    });

    const remember = Boolean(rememberMe);

    // Always store in active sessionStorage
    try {
      sessionStorage.setItem(STORAGE_KEYS.TOKEN, cleanToken);
      sessionStorage.setItem(STORAGE_KEYS.NAME, userName);
      sessionStorage.setItem(STORAGE_KEYS.EMAIL, userEmail);
      sessionStorage.setItem(STORAGE_KEYS.USER, userJson);
    } catch (e) {
      console.warn('[SY-DERA Auth] sessionStorage unavailable:', e);
    }

    // Handle persistent localStorage
    try {
      if (remember) {
        localStorage.setItem(STORAGE_KEYS.REMEMBER, 'true');
        localStorage.setItem(STORAGE_KEYS.TOKEN, cleanToken);
        localStorage.setItem(STORAGE_KEYS.NAME, userName);
        localStorage.setItem(STORAGE_KEYS.EMAIL, userEmail);
        localStorage.setItem(STORAGE_KEYS.USER, userJson);
      } else {
        localStorage.removeItem(STORAGE_KEYS.REMEMBER);
        localStorage.removeItem(STORAGE_KEYS.TOKEN);
        localStorage.removeItem(STORAGE_KEYS.NAME);
        localStorage.removeItem(STORAGE_KEYS.EMAIL);
        localStorage.removeItem(STORAGE_KEYS.USER);
      }
    } catch (e) {
      console.warn('[SY-DERA Auth] localStorage unavailable:', e);
    }
  }

  function clearSession() {
    [sessionStorage, localStorage].forEach(store => {
      try {
        store.removeItem(STORAGE_KEYS.TOKEN);
        store.removeItem(STORAGE_KEYS.NAME);
        store.removeItem(STORAGE_KEYS.EMAIL);
        store.removeItem(STORAGE_KEYS.USER);
        store.removeItem(STORAGE_KEYS.REMEMBER);
      } catch (_) {}
    });
  }

  function isAuthenticated() {
    return Boolean(getToken());
  }

  function getAuthHeaders(customHeaders = {}) {
    const headers = {
      'Accept': 'application/json',
      ...customHeaders
    };
    const token = getToken();
    if (token) {
      headers['Authorization'] = `Bearer ${token}`;
    }
    return headers;
  }

  // Deduplicate concurrent verify calls
  let _verifyPromise = null;

  async function verifySession(options = {}) {
    const force = Boolean(options.force);
    const token = getToken();

    if (!token) {
      return null;
    }

    if (_verifyPromise && !force) {
      return _verifyPromise;
    }

    _verifyPromise = (async () => {
      try {
        const url = `${getApiBase()}/api/v1/auth/me`;
        const res = await fetch(url, {
          method: 'GET',
          headers: getAuthHeaders()
        });

        if (res.status === 401) {
          console.warn('[SY-DERA Auth] Session verification returned 401 Unauthorized. Genuine invalid/expired token.');
          clearSession();
          return null;
        }

        if (res.ok) {
          const profile = await res.json();
          const userObj = profile.user || profile.data || profile;
          if (userObj && typeof userObj === 'object') {
            // Update session cache without changing rememberMe flag
            const remember = isRememberMe();
            setSession(token, userObj, remember);
            return userObj;
          }
        }

        // If backend returned 5xx or another error, do NOT delete session!
        console.warn(`[SY-DERA Auth] /auth/me returned HTTP ${res.status}. Preserving current session cache.`);
        return getUser();
      } catch (networkError) {
        // Network timeout / offline / server down: NEVER delete user's stored token!
        console.warn('[SY-DERA Auth] Backend unavailable during session verification. Preserving offline session cache.', networkError);
        return getUser();
      } finally {
        _verifyPromise = null;
      }
    })();

    return _verifyPromise;
  }

  async function apiFetch(path, options = {}) {
    const apiBase = getApiBase();
    const url = path.startsWith('http://') || path.startsWith('https://')
      ? path
      : `${apiBase}${path.startsWith('/') ? path : '/' + path}`;

    const headers = getAuthHeaders(options.headers || {});
    if (options.body && typeof options.body === 'string' && !headers['Content-Type']) {
      headers['Content-Type'] = 'application/json';
    }

    return fetch(url, {
      ...options,
      headers
    });
  }

  async function loadPreferences() {
    const cachedUser = getUser();
    let prefs = (cachedUser && cachedUser.preferences) ? { ...cachedUser.preferences } : {};

    // Restore locally saved theme if not in prefs
    let localTheme = 'light';
    try {
      localTheme = localStorage.getItem(STORAGE_KEYS.THEME) || 'light';
    } catch (_) {}
    if (!prefs.theme) prefs.theme = localTheme;

    // Refresh from backend if token exists
    if (getToken()) {
      try {
        const res = await apiFetch('/api/v1/auth/me');
        if (res.ok) {
          const data = await res.json();
          if (data && data.preferences) {
            prefs = { ...prefs, ...data.preferences };
            if (prefs.theme) {
              try { localStorage.setItem(STORAGE_KEYS.THEME, prefs.theme); } catch (_) {}
            }
          }
        }
      } catch (_) {}
    }
    return prefs;
  }

  async function savePreferences(prefs) {
    if (!prefs || typeof prefs !== 'object') return;

    if (prefs.theme) {
      try { localStorage.setItem(STORAGE_KEYS.THEME, prefs.theme); } catch (_) {}
    }

    const cachedUser = getUser() || {};
    cachedUser.preferences = { ...(cachedUser.preferences || {}), ...prefs };
    try {
      const uJson = JSON.stringify(cachedUser);
      sessionStorage.setItem(STORAGE_KEYS.USER, uJson);
      if (isRememberMe()) localStorage.setItem(STORAGE_KEYS.USER, uJson);
    } catch (_) {}

    if (getToken()) {
      try {
        await apiFetch('/api/v1/auth/preferences', {
          method: 'PUT',
          body: JSON.stringify(prefs)
        });
      } catch (err) {
        console.warn('[SY-DERA Auth] Could not persist preferences to server:', err.message);
      }
    }
  }

  function requireAuth(redirectPath = '../03_login/code.html') {
    if (!isAuthenticated()) {
      window.location.replace(redirectPath);
      return false;
    }
    return true;
  }

  function redirectIfAuth(dashboardPath = '../05_home_dashboard/code.html') {
    if (isAuthenticated()) {
      window.location.replace(dashboardPath);
      return true;
    }
    return false;
  }

  function logout(redirectPath = '../03_login/code.html') {
    clearSession();
    window.location.replace(redirectPath);
  }

  // Export public API
  window.SYDeraAccount = {
    STORAGE_KEYS,
    getApiBase,
    getToken,
    token: getToken, // alias for backwards compatibility
    getUser,
    user: getUser,
    isAuthenticated,
    isRememberMe,
    setSession,
    clearSession,
    getAuthHeaders,
    verifySession,
    apiFetch,
    loadPreferences,
    savePreferences,
    requireAuth,
    redirectIfAuth,
    logout
  };

})(typeof window !== 'undefined' ? window : this);
