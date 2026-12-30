const params = new URLSearchParams(location.search);
const action = PAGE_ORDER.find((item) => item.id === params.get("id"));
const title = document.querySelector("#title");
const note = document.querySelector("#note");
const stage = document.querySelector("#stage");
const nextSlot = document.querySelector("#next");

function clipsOf(item) {
  if (item.clips) return item.clips;
  return [
    { title: "仿真", tag: "仿真", src: item.sim },
    { title: "真机", tag: "真机", src: item.real },
  ];
}

function renderClip(clip) {
  const card = document.createElement("article");
  card.className = "clip";

  const head = document.createElement("div");
  head.className = "clip-head";
  const heading = document.createElement("div");
  heading.className = "clip-title";
  heading.textContent = clip.title;
  const tag = document.createElement("div");
  tag.className = "clip-tag";
  tag.textContent = clip.tag;
  head.append(heading, tag);

  const player = document.createElement("div");
  player.className = "player";

  if (!clip.src) {
    const empty = document.createElement("div");
    empty.className = "player-empty";
    empty.textContent = "暂无对应视频";
    player.append(empty);
  } else {
    const video = document.createElement("video");
    video.controls = true;
    video.playsInline = true;
    video.preload = clip.preload ?? "metadata";
    video.src = clip.src;
    video.addEventListener("error", () => {
      player.replaceChildren();
      const empty = document.createElement("div");
      empty.className = "player-empty";
      empty.textContent = "视频无法播放";
      player.append(empty);
    });
    player.append(video);
  }

  card.append(head, player);
  return card;
}

if (!action) {
  title.textContent = "未找到该动作";
  note.textContent = "请返回首页重新选择。";
  stage.remove();
} else {
  document.title = `${action.name} · 动作对照`;
  title.textContent = action.name;
  const clips = clipsOf(action);
  if (action.note) note.textContent = action.note;
  else if (action.clips) note.textContent = "以下为真机识物，不与仿真对照。";
  else note.textContent = "左侧为仿真，右侧为真机，使用同一动作名称。";
  if (clips.length === 1) stage.classList.add("stage-single");
  clips.forEach((clip) => stage.append(renderClip(clip)));

  const next = PAGE_ORDER[PAGE_ORDER.indexOf(action) + 1];
  if (next) {
    const section = document.createElement("section");
    section.className = "next-block";
    const heading = document.createElement("h2");
    heading.className = "group-title";
    heading.textContent = "下一个";

    const card = document.createElement("div");
    card.className = "group-card";
    const row = document.createElement("a");
    row.className = "action-row next-row";
    row.href = `detail.html?id=${encodeURIComponent(next.id)}`;

    const num = document.createElement("span");
    num.className = "index";
    const homeIndex = FULL_DEMOS.includes(next)
      ? FULL_DEMOS.indexOf(next) + 1
      : ACTIONS.indexOf(next) + 1;
    num.textContent = String(homeIndex).padStart(2, "0");

    const nameLine = document.createElement("div");
    nameLine.className = "name-line";
    const name = document.createElement("span");
    name.className = "action-name";
    name.textContent = next.name;
    nameLine.append(name);

    const button = document.createElement("span");
    button.className = "btn";
    button.textContent = "查看";

    row.append(num, nameLine, button);
    card.append(row);
    section.append(heading, card);
    nextSlot.append(section);
  }
}
