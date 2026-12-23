(function () {
  try {
    if (!sessionStorage.getItem('gymhelper_session_alive')) {
      sessionStorage.setItem('gymhelper_session_alive', '1');
      Object.keys(localStorage).forEach(function (k) {
        if (k.indexOf('gymhelper') === 0) localStorage.removeItem(k);
      });
      fetch('/api/session/reset', { method: 'POST', keepalive: true }).then(function (r) {
        if (r.ok && window.location.pathname !== '/' && window.location.pathname !== '/setup') {
          window.location.reload();
        }
      }).catch(function () {});
    }
  } catch (e) {}
})();
