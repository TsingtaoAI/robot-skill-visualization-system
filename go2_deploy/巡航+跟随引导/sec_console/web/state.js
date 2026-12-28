"use strict";
const $ = (s) => document.querySelector(s),
  token = new URLSearchParams(location.search).get("token") || "",
  state = {
    maps: [],
    id: null,
    grid: null,
    image: null,
    doc: {
      revision: 0,
      waypoints: [],
      route: { waypoint_ids: [], loop: false },
    },
    selected: null,
    mode: "inspect",
    dirty: false,
    live: false,
    robot: null,
    tab: "waypoints",
    scale: 1,
    ox: 0,
    oy: 0,
    opSeen: null,
  };
const canvas = $("#mapCanvas"),
  context = canvas.getContext("2d");
let resizeTimer,
  toastTimer,
  lastMapUpdate = -1;
