function renderSection(parent, titleText, items, indexOf) {
  const section = document.createElement("section");
  const title = document.createElement("h2");
  title.className = "group-title";
  title.textContent = titleText;

  const card = document.createElement("div");
  card.className = "group-card";

  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "action-row";

    const num = document.createElement("span");
    num.className = "index";
    num.textContent = String(indexOf(item)).padStart(2, "0");

    const nameLine = document.createElement("div");
    nameLine.className = "name-line";
    const name = document.createElement("span");
    name.className = "action-name";
    name.textContent = item.name;
    nameLine.append(name);
    if (item.tag) {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = item.tag;
      nameLine.append(tag);
    }

    const link = document.createElement("a");
    link.className = "btn";
    link.href = `detail.html?id=${encodeURIComponent(item.id)}`;
    link.textContent = "查看";

    row.append(num, nameLine, link);
    card.append(row);
  });

  section.append(title, card);
  parent.append(section);
}

renderSection(
  document.querySelector("#overview"),
  "完整流程",
  FULL_DEMOS,
  (item) => FULL_DEMOS.indexOf(item) + 1,
);

const catalog = document.querySelector("#catalog");
GROUP_ORDER.forEach((group) => {
  const items = ACTIONS.filter((item) => item.group === group);
  if (!items.length) return;
  renderSection(catalog, group, items, (item) => ACTIONS.indexOf(item) + 1);
});
