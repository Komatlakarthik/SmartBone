// Minimal line-icon set (24x24, stroke = currentColor). Usage: <i data-icon="name"></i>
const ICONS = {
  sidebar: '<rect x="3.5" y="4.5" width="17" height="15" rx="2.5"/><path d="M9.5 4.5v15"/>',
  logo: '<g transform="translate(-1.5 -1.4) scale(.42)" stroke-width="4"><path d="M26 7v11.5c0 4.5-9 5.5-9 11.5 0 4 3.6 6 7.6 5.2 3.2-.6 5-2.9 7.4-2.9s4.2 2.3 7.4 2.9c4 .8 7.6-1.2 7.6-5.2 0-6-9-7-9-11.5V7"/><path d="M26 57.5v-5c0-4-9-5-9-9.5h30c0 4.5-9 5.5-9 9.5v5"/><path d="M9 39h46" stroke="#5b70ff" stroke-width="3"/></g>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  chevLeft: '<path d="M14.5 6 8.5 12l6 6"/>',
  chevRight: '<path d="M9.5 6l6 6-6 6"/>',
  clock: '<circle cx="12" cy="12" r="8"/><path d="M12 8v4.2l2.6 1.6"/>',
  code: '<path d="M8.5 8 4.5 12l4 4M15.5 8l4 4-4 4"/>',
  play: '<path d="M8 5.8v12.4a.6.6 0 0 0 .9.5l9.6-6.2a.6.6 0 0 0 0-1L8.9 5.3a.6.6 0 0 0-.9.5z"/>',
  share: '<path d="M12 15V4.5M8 8.5l4-4 4 4"/><path d="M5 13v4.5A2 2 0 0 0 7 19.5h10a2 2 0 0 0 2-2V13"/>',
  type: '<path d="M5 7V5.5h14V7M12 5.5v13M9.5 18.5h5"/>',
  layers: '<path d="M12 4 3.5 8.5 12 13l8.5-4.5L12 4z"/><path d="m3.5 12.5 8.5 4.5 8.5-4.5"/><path d="m3.5 16.2 8.5 4.3 8.5-4.3" opacity=".55"/>',
  spline: '<circle cx="5.5" cy="18.5" r="2"/><circle cx="18.5" cy="5.5" r="2"/><path d="M7.4 17.8C14 16.5 8 8 16.6 6.2"/>',
  eraser: '<path d="m8.5 19.5-4-4a1.6 1.6 0 0 1 0-2.3l8.7-8.7a1.6 1.6 0 0 1 2.3 0l4 4a1.6 1.6 0 0 1 0 2.3l-7.3 7.4"/><path d="M8.5 19.5h11M8.8 9l6.2 6.2"/>',
  crosshair: '<circle cx="12" cy="12" r="7.5"/><path d="M12 2.5v4M12 17.5v4M2.5 12h4M17.5 12h4"/>',
  clip: '<path d="m20 11.5-7.9 7.9a5 5 0 0 1-7.1-7.1l8.3-8.2a3.3 3.3 0 0 1 4.7 4.7l-8.3 8.3a1.7 1.7 0 0 1-2.4-2.4l7.6-7.6"/>',
  gear: '<circle cx="12" cy="12" r="3"/><path d="M12 2.8v2.4M12 18.8v2.4M2.8 12h2.4M18.8 12h2.4M5.5 5.5l1.7 1.7M16.8 16.8l1.7 1.7M5.5 18.5l1.7-1.7M16.8 7.2l1.7-1.7"/>',
  x: '<path d="M7 7l10 10M17 7 7 17"/>',
  square: '<rect x="5.5" y="5.5" width="13" height="13" rx="2.5"/>',
  upload: '<path d="M12 15V5M8 9l4-4 4 4"/><path d="M5 15v2.5A1.5 1.5 0 0 0 6.5 19h11a1.5 1.5 0 0 0 1.5-1.5V15"/>',
  spark: '<path d="M12 3c.6 4.6 3.4 7.4 8 8-4.6.6-7.4 3.4-8 8-.6-4.6-3.4-7.4-8-8 4.6-.6 7.4-3.4 8-8z"/>',
  eye: '<path d="M2.5 12s3.5-6.5 9.5-6.5 9.5 6.5 9.5 6.5-3.5 6.5-9.5 6.5S2.5 12 2.5 12z"/><circle cx="12" cy="12" r="2.8"/>',
  pointer: '<path d="M5.5 4.5 18.5 10l-5.6 1.9-1.9 5.6z"/><path d="m13 12 5 5"/>',
  star: '<path d="m12 4 2.4 5 5.4.6-4 3.7 1.1 5.4L12 16l-4.9 2.7 1.1-5.4-4-3.7 5.4-.6z"/>',
  mouse: '<rect x="6.5" y="3.5" width="11" height="17" rx="5.5"/><path d="M12 7v3.5"/>',
  bag: '<path d="M6 8h12l-1 11.5H7z"/><path d="M9 8V6.5a3 3 0 0 1 6 0V8"/>',
  bulb: '<path d="M9 17.5h6M10 20.5h4"/><path d="M12 3.5a5.5 5.5 0 0 0-3.3 9.9c.5.4.8 1 .8 1.6v.5h5v-.5c0-.6.3-1.2.8-1.6A5.5 5.5 0 0 0 12 3.5z"/>',
  box: '<path d="M12 3 4 7.5v9L12 21l8-4.5v-9z"/><path d="M4 7.5 12 12l8-4.5M12 12v9"/>',
  camera: '<path d="M4 8.5A1.5 1.5 0 0 1 5.5 7h2l1.5-2h6l1.5 2h2A1.5 1.5 0 0 1 20 8.5v9a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 17.5z"/><circle cx="12" cy="13" r="3.3"/>',
  file: '<path d="M6.5 3.5h7l4 4v13h-11z"/><path d="M13.5 3.5v4h4M9 12.5h6M9 16h6"/>',
  wrap: '<path d="M4 6.5h16M4 12h13a3 3 0 0 1 0 6h-4"/><path d="m14.5 15.5-2 2.5 2 2.5M4 17.5h5"/>',
  expand: '<path d="M14.5 4.5h5v5M9.5 19.5h-5v-5M19.5 4.5l-6 6M4.5 19.5l6-6"/>',
  grip: '<circle cx="9" cy="7" r="1"/><circle cx="15" cy="7" r="1"/><circle cx="9" cy="12" r="1"/><circle cx="15" cy="12" r="1"/><circle cx="9" cy="17" r="1"/><circle cx="15" cy="17" r="1"/>',
  palette: '<path d="M12 3.5a8.5 8.5 0 0 0 0 17c1.2 0 1.8-.9 1.4-1.9-.5-1.1.3-2.1 1.4-2.1H17a3.5 3.5 0 0 0 3.5-3.5c0-5.3-3.8-9.5-8.5-9.5z"/><circle cx="7.8" cy="11" r="1"/><circle cx="10.5" cy="7.5" r="1"/><circle cx="15" cy="8" r="1"/>',
  crop: '<path d="M7 3.5V17h13.5M3.5 7H17v13.5"/>',
  bolt: '<path d="M13 3 5.5 13.5H12L11 21l7.5-10.5H12z"/>',
  drop: '<path d="M12 3.5s6 6.4 6 10.5a6 6 0 0 1-12 0c0-4.1 6-10.5 6-10.5z"/>',
  zoomIn: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 4.5 4.5M10.5 7.5v6M7.5 10.5h6"/>',
  zoomOut: '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 4.5 4.5M7.5 10.5h6"/>',
  rotate: '<path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3"/><path d="M19.5 4.5v4h-4"/>',
  cube: '<path d="M12 3.5 4.5 7.5v9L12 20.5l7.5-4v-9z"/><path d="M4.5 7.5 12 11.5l7.5-4M12 11.5v9"/>',
  target: '<circle cx="12" cy="12" r="7.5"/><circle cx="12" cy="12" r="2.5"/>',
  fullscreen: '<path d="M4.5 9V4.5H9M15 4.5h4.5V9M19.5 15v4.5H15M9 19.5H4.5V15"/>',
  puzzle: '<path d="M9 4.5h3.2v1.3a1.8 1.8 0 1 0 3.6 0V4.5H19v4.2h-1.3a1.8 1.8 0 1 0 0 3.6H19v7.2H5v-15z"/>',
};

function icon(name, cls = "") {
  const body = ICONS[name] || "";
  return `<svg class="ico ${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;
}

function hydrateIcons(root = document) {
  root.querySelectorAll("[data-icon]").forEach((el) => {
    if (el.dataset.iconDone) return;
    el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon));
    el.dataset.iconDone = "1";
  });
}
