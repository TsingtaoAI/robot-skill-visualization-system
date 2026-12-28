"use strict";
(() => {
  const dialog = document.getElementById('followDialog');
  const frame = document.getElementById('followFrame');
  const open = document.getElementById('openFollower');
  const show = () => {
    if (dialog.open) return;
    const next = new URL('/follow', location.href);
    next.searchParams.set('token', new URL(location.href).searchParams.get('token') || '');
    frame.src = next.href;
    dialog.showModal();
    window.dispatchEvent(new CustomEvent('sec-follow-visibility',{detail:true}));
  };
  open.onclick = show;
  document.getElementById('closeFollower').onclick = () => dialog.close();
  dialog.addEventListener('close', () => {
    frame.removeAttribute('src');
    window.dispatchEvent(new CustomEvent('sec-follow-visibility',{detail:false}));
    if (location.hash === '#follow') history.replaceState(null, '', location.pathname + location.search);
    open.focus();
  });
  window.addEventListener('hashchange', () => { if (location.hash === '#follow') show(); });
  if (location.hash === '#follow') show();
})();
