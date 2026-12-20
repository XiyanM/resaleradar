"use strict";

const API_BASE = "https://resaleradar.onrender.com";

const FLAT_MODELS = [
  "Improved",
  "New Generation",
  "DBSS",
  "Standard",
  "Apartment",
  "Simplified",
  "Model A",
  "Premium Apartment",
  "Adjoined flat",
  "Model A-Maisonette",
  "Maisonette",
  "Type S1",
  "Type S2",
  "Model A2",
  "Terrace",
  "Improved-Maisonette",
  "Premium Maisonette",
  "Multi Generation",
  "Premium Apartment Loft",
  "2-room",
  "3Gen",
];

const FLAT_TYPES = [
  ["1 ROOM", "1 Room"],
  ["2 ROOM", "2 Room"],
  ["3 ROOM", "3 Room"],
  ["4 ROOM", "4 Room"],
  ["5 ROOM", "5 Room"],
  ["EXECUTIVE", "Executive"],
  ["MULTI-GENERATION", "Multi-generation"],
];

const ADDRESS_HINT = "HDB block address only — no unit number needed";
const MAX_COMBOS = 5; // layouts listed per flat type; covers 99% of blocks

// Block auto-fill: the address's resale history pre-fills the form.
const block = { query: null, place: null }; // address the form was filled for
const lookups = new Map(); // normalised address -> Promise of { lat, lon, blk, profile }
const autofilled = new Set(); // ids of fields whose value came from a profile

let lastPrediction = null;
let lastPayload = null;
let lastAssumption = null; // layout "Not sure" assumed for the last prediction
let leafletMap = null;
let flatMarker = null;
let currentCPI = 102.858; // fallback until /market-data loads
let baseCPI = 100.0; // fallback until /market-data loads

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

// Shared chart theme (system font, hairline grid, teal/red semantics)
const CHART = {
  font: '-apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, "Segoe UI", Roboto, sans-serif',
  ink: "#0F1923",
  muted: "#5B6878",
  grid: "rgba(15, 25, 35, 0.07)",
  zero: "rgba(15, 25, 35, 0.25)",
  teal: "#00A896",
  negative: "#E5484D",
};

function showChartLoadingState() {
  document.getElementById("town-chart").innerHTML =
    '<div class="chart-status">Loading market data…</div>';
  document.getElementById("trend-chart").innerHTML =
    '<div class="chart-status">Loading market data…</div>';
}

function showChartErrorState() {
  const msg =
    '<div class="chart-status chart-status-error">Unable to load market data. <button onclick="fetchMarketData()">Retry</button></div>';
  document.getElementById("town-chart").innerHTML = msg;
  document.getElementById("trend-chart").innerHTML = msg;
}

async function fetchMarketData(attempt = 1) {
  const MAX_ATTEMPTS = 3;
  const RETRY_DELAY_MS = 4000; // backend cold start can take up to ~60s; a few short retries covers most cases without a long single wait

  if (attempt === 1) showChartLoadingState();

  try {
    const res = await fetch(`${API_BASE}/market-data`);
    if (!res.ok) throw new Error("Failed to fetch market data");
    const data = await res.json();
    currentCPI = data.current_cpi;
    baseCPI = data.base_cpi;
    renderExplorerCharts(
      data.town_medians,
      data.trend_labels,
      data.trend_values
    );
  } catch (err) {
    console.warn(
      `Market data fetch failed (attempt ${attempt}/${MAX_ATTEMPTS}):`,
      err.message
    );
    if (attempt < MAX_ATTEMPTS) {
      setTimeout(() => fetchMarketData(attempt + 1), RETRY_DELAY_MS);
    } else {
      showChartErrorState();
    }
  }
}
function initScrollAnimations() {
  if (!("IntersectionObserver" in window)) {
    document
      .querySelectorAll(".fade-up")
      .forEach((el) => el.classList.add("visible"));
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
          observer.unobserve(entry.target);
        }
      });
    },
    {
      threshold: 0.12,
      rootMargin: "0px 0px -40px 0px",
    }
  );

  document.querySelectorAll(".fade-up").forEach((el) => observer.observe(el));
}

function initDropdowns() {
  const modelSelect = document.getElementById("flat_model");
  FLAT_MODELS.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    modelSelect.appendChild(opt);
  });
}

function toTitleCase(str) {
  return str.toLowerCase().replace(/(?:^|\s|\/)\S/g, (c) => c.toUpperCase());
}

function storeyMidpoint(rangeStr) {
  const parts = rangeStr.split(" TO ");
  if (parts.length !== 2) return null;
  const lo = parseInt(parts[0], 10);
  const hi = parseInt(parts[1], 10);
  if (isNaN(lo) || isNaN(hi)) return null;
  return (lo + hi) / 2;
}

function remainingLease(leaseStart, txYear) {
  return 99 - (txYear - leaseStart);
}

async function geocodeAddress(address) {
  const res = await fetch(
    `${API_BASE}/geocode?q=${encodeURIComponent(address)}`
  );
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Address lookup failed");
  }
  const data = await res.json();
  if (!data.results || data.results.length === 0) {
    throw new Error(
      'Address not found. Try a more specific address, e.g. "123 Ang Mo Kio Ave 3".'
    );
  }
  // Prefer a result that is a numbered block: its BLK_NO finds the profile.
  const hasBlock = (r) => r.BLK_NO && r.BLK_NO !== "NIL";
  const top = data.results.find(hasBlock) || data.results[0];
  return {
    lat: parseFloat(top.LATITUDE),
    lon: parseFloat(top.LONGITUDE),
    blk: hasBlock(top) ? top.BLK_NO : null,
  };
}

// Resolves to the block's profile, or null when it has no resale history.
// Throws on other failures so the caller can say the lookup failed.
async function fetchBlockProfile(lat, lon, blk) {
  if (!blk) return null;
  const params = new URLSearchParams({ lat, lon, blk });
  const res = await fetch(`${API_BASE}/block-profile?${params}`);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`Server error ${res.status}`);
  return res.json();
}

function normaliseAddress(address) {
  return address.trim().replace(/\s+/g, " ").toUpperCase();
}

// One lookup per address, shared by the field's change handler and Predict.
// Auto-fill is a convenience: a failed profile fetch never blocks a prediction.
function lookupAddress(query) {
  if (!lookups.has(query)) {
    const lookup = geocodeAddress(query).then(async (place) => {
      try {
        return { ...place, profile: await fetchBlockProfile(place.lat, place.lon, place.blk) };
      } catch (err) {
        console.warn("Block profile lookup failed:", err.message);
        lookups.delete(query); // try again next time
        return { ...place, profile: null, profileFailed: true };
      }
    });
    lookup.catch(() => lookups.delete(query));
    lookups.set(query, lookup);
  }
  return lookups.get(query);
}

function isCurrentAddress(query) {
  return normaliseAddress(document.getElementById("address").value) === query;
}

// Look up the address in the field and fill the form from its block.
// Returns { lat, lon, blk, profile }; throws if the address can't be found.
async function commitAddress() {
  const query = normaliseAddress(document.getElementById("address").value);
  if (!query) {
    resetBlock();
    return null;
  }
  if (query === block.query) return block.place;

  setAddressHint("Looking up this block…", "is-loading");
  let place;
  try {
    place = await lookupAddress(query);
  } catch (err) {
    if (isCurrentAddress(query)) setAddressHint(err.message, "is-error");
    throw err;
  }
  // The address may have changed while this lookup was in flight.
  if (isCurrentAddress(query) && query !== block.query) applyPlace(query, place);
  return place;
}

function applyPlace(query, place) {
  clearAutofilled();
  block.query = query;
  block.place = place;
  const profile = place.profile;
  renderFlatTypeOptions(profile);

  if (profile) {
    // Fill only empty fields: never overwrite what the user typed.
    const lease = document.getElementById("lease_start");
    if (!lease.value) {
      lease.value = profile.lease_commence_date;
      autofilled.add("lease_start");
    }
    const flatType = document.getElementById("flat_type");
    const types = Object.keys(profile.flat_types);
    if (types.length === 1 && !flatType.value) {
      flatType.value = types[0];
      autofilled.add("flat_type");
    }
  }
  renderLease();
  renderCombos();

  if (profile) {
    setAddressHint(`Blk ${profile.block} ${toTitleCase(profile.street_name)}`, "is-match");
  } else if (place.profileFailed) {
    setAddressHint("Couldn't load this block's history. Enter the details below.", "");
  } else {
    setAddressHint("No resale history for this block. Enter the details below.", "");
  }
}

function resetBlock() {
  clearAutofilled();
  block.query = null;
  block.place = null;
  renderFlatTypeOptions(null);
  renderLease();
  renderCombos();
  setAddressHint(ADDRESS_HINT, "");
}

function setAddressHint(text, state) {
  const hint = document.getElementById("address-hint");
  hint.textContent = text;
  hint.className = `field-hint ${state}`.trim();
}

// Empty the fields a profile filled (all of them, or just `ids`).
function clearAutofilled(ids = [...autofilled]) {
  ids.forEach((id) => {
    if (!autofilled.delete(id)) return;
    document.getElementById(id).value = "";
  });
}

// Flat types sold in the block come first; every type stays selectable,
// since a block's history can miss a type it contains.
function renderFlatTypeOptions(profile) {
  const select = document.getElementById("flat_type");
  const current = select.value;
  const option = ([value, label]) => new Option(label, value);
  const sold = profile ? FLAT_TYPES.filter(([v]) => v in profile.flat_types) : [];

  select.replaceChildren(new Option("Select type", ""));
  if (sold.length && sold.length < FLAT_TYPES.length) {
    const group = (label, types) => {
      const el = document.createElement("optgroup");
      el.label = label;
      el.append(...types.map(option));
      return el;
    };
    const others = FLAT_TYPES.filter(([v]) => !(v in profile.flat_types));
    select.append(group("Sold in this block", sold), group("Other types", others));
  } else {
    select.append(...FLAT_TYPES.map(option));
  }
  select.value = current;
}

function renderLease() {
  const lease = document.getElementById("lease_start");
  const hint = document.getElementById("lease-hint");
  const profile = block.place?.profile;
  const locked = autofilled.has("lease_start");
  lease.readOnly = locked;

  if (profile && locked) {
    const others = profile.lease_commence_dates.filter(
      (y) => y !== profile.lease_commence_date
    );
    const also = others.length ? ` (also recorded: ${others.join(", ")})` : "";
    hint.innerHTML = `From past resales${also}. <button type="button" class="link-btn" id="lease-edit">Edit</button>`;
  } else if (profile && lease.value && Number(lease.value) !== profile.lease_commence_date) {
    hint.textContent = `Past resales in this block show ${profile.lease_commence_date}.`;
  } else {
    hint.classList.add("hidden");
    return;
  }
  hint.classList.remove("hidden");
}

function unlockLease() {
  autofilled.delete("lease_start");
  renderLease();
  const lease = document.getElementById("lease_start");
  lease.focus();
  lease.select();
}

// The block's (model, area) combinations for the chosen flat type.
function currentCombos() {
  const profile = block.place?.profile;
  const type = document.getElementById("flat_type").value;
  return profile?.flat_types[type]?.slice(0, MAX_COMBOS) ?? [];
}

function comboLabel(c) {
  return `${c.flat_model} · ${c.floor_area_sqm} sqm`;
}

function renderCombos() {
  const group = document.getElementById("combo-group");
  const select = document.getElementById("combo");
  // Model and area filled for another flat type no longer apply.
  clearAutofilled(["flat_model", "floor_area"]);

  const combos = currentCombos();
  if (!combos.length) {
    group.classList.add("hidden");
    setManualFieldsVisible(true);
    return;
  }

  select.replaceChildren(
    ...combos.map((c, i) => new Option(`${comboLabel(c)} (${c.count} sold)`, String(i)))
  );
  if (combos.length > 1) select.append(new Option("Not sure — use the most common", "unsure"));
  select.append(new Option("Other — enter manually", "other"));

  // Keep model and area the user typed; otherwise one choice is a given,
  // and with several the honest default is the range.
  const typed =
    document.getElementById("flat_model").value &&
    document.getElementById("floor_area").value;
  select.value = typed ? "other" : combos.length > 1 ? "unsure" : "0";
  group.classList.remove("hidden");
  applyCombo();
}

// Copy the chosen combination into the model and area fields, which
// buildPayload reads. "Not sure" fills the most common one.
function applyCombo() {
  const value = document.getElementById("combo").value;
  if (value === "other") {
    setManualFieldsVisible(true);
    return;
  }
  const combo = currentCombos()[value === "unsure" ? 0 : Number(value)];
  document.getElementById("flat_model").value = combo.flat_model;
  document.getElementById("floor_area").value = combo.floor_area_sqm;
  autofilled.add("flat_model");
  autofilled.add("floor_area");
  setManualFieldsVisible(false);
}

function setManualFieldsVisible(visible) {
  document.getElementById("flat-model-group").classList.toggle("hidden", !visible);
  document.getElementById("floor-area-group").classList.toggle("hidden", !visible);
}

// With "Not sure", the most common combination the prediction assumes
// (plus its flat type, for the note under the price); otherwise null.
function assumedCombo() {
  const group = document.getElementById("combo-group");
  const unsure =
    !group.classList.contains("hidden") &&
    document.getElementById("combo").value === "unsure";
  if (!unsure) return null;
  return { ...currentCombos()[0], flat_type: document.getElementById("flat_type").value };
}

// "Change" under the price: take the user to the layout picker.
function focusLayoutPicker() {
  const combo = document.getElementById("combo");
  combo.scrollIntoView({ block: "center" });
  combo.focus({ preventScroll: true });
}

function initBlockLookup() {
  const address = document.getElementById("address");
  const commit = () => commitAddress().catch(() => {}); // the hint shows errors
  address.addEventListener("change", commit);
  address.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      commit();
    }
  });
  // A stale "filled from" line is misleading once the address is edited.
  address.addEventListener("input", () => {
    if (block.query && !isCurrentAddress(block.query)) setAddressHint(ADDRESS_HINT, "");
  });

  // Editing a filled value makes it the user's own.
  document.getElementById("lease_start").addEventListener("input", () => {
    autofilled.delete("lease_start");
    renderLease();
  });
  document.getElementById("lease-hint").addEventListener("click", (e) => {
    if (e.target.id === "lease-edit") unlockLease();
  });
  document.getElementById("flat_type").addEventListener("change", () => {
    autofilled.delete("flat_type");
    renderCombos();
  });
  document.getElementById("combo").addEventListener("change", applyCombo);
  document.getElementById("result-note").addEventListener("click", (e) => {
    if (e.target.id === "change-layout") focusLayoutPicker();
  });
  document.getElementById("flat_model").addEventListener("change", () =>
    autofilled.delete("flat_model")
  );
  document.getElementById("floor_area").addEventListener("input", () =>
    autofilled.delete("floor_area")
  );
}

// Checks run in form order, so the first missing field named is the
// highest one on the page (the flat type decides which fields show below it).
function buildPayload(lat, lon) {
  const flat_type = document.getElementById("flat_type").value;
  if (!flat_type) throw new Error("Flat type is required.");

  const flat_model = document.getElementById("flat_model").value;
  if (!flat_model) throw new Error("Flat model is required.");

  const floor_area_sqm = parseFloat(
    document.getElementById("floor_area").value
  );
  if (isNaN(floor_area_sqm)) throw new Error("Floor area is required.");

  const storeyRange = document.getElementById("storey").value;
  if (!storeyRange) throw new Error("Storey range is required.");
  const storey_midpoint = storeyMidpoint(storeyRange);

  const leaseStart = parseInt(document.getElementById("lease_start").value, 10);
  if (isNaN(leaseStart))
    throw new Error("Lease commencement year is required.");

  const txMonth = document.getElementById("transaction_month").value;
  if (!txMonth) throw new Error("Transaction month is required.");
  const [txYear, txMonthNum] = txMonth.split("-").map(Number);

  const remaining_lease_years = remainingLease(leaseStart, txYear);
  if (remaining_lease_years < 0 || remaining_lease_years > 99) {
    throw new Error(
      "Remaining lease is out of range. Check lease commencement year."
    );
  }

  return {
    flat_type,
    flat_model,
    storey_midpoint,
    floor_area_sqm,
    lease_commence_date: leaseStart,
    transaction_year: txYear,
    transaction_month: txMonthNum,
    lat,
    lon,
  };
}

// The price is driven by a critically damped spring (damping 1.0). A new
// target re-aims the running spring, so value *and* velocity carry through:
// interrupting mid-count never jumps or restarts from zero.
const priceSpring = { value: 0, velocity: 0, target: 0, raf: 0, last: 0 };
const PRICE_RESPONSE = 0.4; // seconds — Apple's "move" spring

function renderPrice(value) {
  document.getElementById("result-price").textContent =
    "SGD " + Math.round(value).toLocaleString("en-SG");
}

function animatePrice(targetValue) {
  const s = priceSpring;
  s.target = targetValue;

  if (reducedMotion.matches) {
    cancelAnimationFrame(s.raf);
    s.raf = 0;
    s.value = targetValue;
    s.velocity = 0;
    renderPrice(targetValue);
    return;
  }

  if (s.raf) return; // already running — it will chase the new target

  const omega = (2 * Math.PI) / PRICE_RESPONSE;
  const SUBSTEP = 1 / 240;
  s.last = performance.now();

  function step(now) {
    let remaining = Math.min((now - s.last) / 1000, 0.05);
    s.last = now;
    while (remaining > 0) {
      const dt = Math.min(remaining, SUBSTEP);
      const accel =
        -omega * omega * (s.value - s.target) - 2 * omega * s.velocity;
      s.velocity += accel * dt;
      s.value += s.velocity * dt;
      remaining -= dt;
    }

    if (Math.abs(s.value - s.target) < 1 && Math.abs(s.velocity) < 20) {
      s.value = s.target;
      s.velocity = 0;
      s.raf = 0;
      renderPrice(s.value);
      return;
    }
    renderPrice(s.value);
    s.raf = requestAnimationFrame(step);
  }
  s.raf = requestAnimationFrame(step);
}

function renderSHAP(shapValues) {
  const entries = Object.entries(shapValues)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .slice(0, 10)
    .reverse();

  const labels = entries.map(([k]) => formatFeatureName(k));
  const values = entries.map(([, v]) => Math.round(v));
  const colors = values.map((v) => (v >= 0 ? CHART.teal : CHART.negative));
  const isMobile = window.innerWidth < 640;

  const trace = {
    type: "bar",
    orientation: "h",
    x: values,
    y: labels,
    marker: { color: colors },
    hovertemplate: "<b>%{y}</b><br>SGD %{x:+,.0f}<extra></extra>",
    hoverlabel: HOVER_LABEL,
  };

  const layout = {
    margin: { t: 8, b: 44, l: isMobile ? 130 : 180, r: 16 },
    xaxis: {
      title: {
        text: "SHAP value (SGD)",
        font: { size: 12, family: CHART.font, color: CHART.muted },
      },
      tickfont: { size: 12, family: CHART.font, color: CHART.muted },
      gridcolor: CHART.grid,
      zeroline: true,
      zerolinecolor: CHART.zero,
      zerolinewidth: 1,
    },
    yaxis: {
      tickfont: { size: 12, family: CHART.font, color: CHART.ink },
      automargin: true,
    },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    height: 320,
    font: { family: CHART.font, color: CHART.ink },
    showlegend: false,
    bargap: 0.35,
  };

  Plotly.react("shap-chart", [trace], layout, {
    responsive: true,
    displayModeBar: false,
  });
}

function formatFeatureName(name) {
  const map = {
    floor_area_sqm: "Floor area (sqm)",
    storey_midpoint: "Storey",
    remaining_lease_years: "Remaining lease (yrs)",
    dist_to_cbd: "Distance to CBD",
    dist_nearest_mrt: "Dist. to nearest MRT",
    dist_nearest_school: "Dist. to nearest school",
    dist_nearest_mall: "Dist. to nearest mall",
    dist_nearest_hawker: "Dist. to nearest hawker",
    dist_nearest_bus_stop: "Dist. to nearest bus stop",
    dist_nearest_expressway: "Dist. to expressway",
    num_mrt_within_1km: "MRT within 1km",
    num_mrt_within_2km: "MRT within 2km",
    num_schools_within_1km: "Schools within 1km",
    num_malls_within_2km: "Malls within 2km",
    num_hawkers_within_500m: "Hawkers within 500m",
    num_bus_stops_within_300m: "Bus stops within 300m",
    num_primary_schools_within_1km: "Primary schools within 1km",
    dist_nearest_primary_school: "Dist. to nearest primary school",
    is_mature_estate: "Mature estate",
    transaction_year: "Transaction year",
    transaction_month: "Transaction month",
    lease_commence_date: "Lease commencement",
    flat_type_encoded: "Flat type",
  };
  if (map[name]) return map[name];
  if (name.startsWith("town_"))
    return "Town: " + toTitleCase(name.replace("town_", "").replace(/_/g, " "));
  if (name.startsWith("flat_model_"))
    return "Model: " + name.replace("flat_model_", "").replace(/_/g, " ");
  return name.replace(/_/g, " ");
}

function initOrUpdateMap(lat, lon, nearestAmenities) {
  if (!leafletMap) {
    const isTouchDevice = window.matchMedia("(pointer: coarse)").matches;

    leafletMap = L.map("map", {
      zoomControl: true,
      scrollWheelZoom: false,
      dragging: !isTouchDevice,
      tap: !isTouchDevice,
    }).setView([lat, lon], 15);

    if (isTouchDevice) {
      const hint = document.getElementById("mapTapHint");
      hint.classList.remove("hidden");
      leafletMap.once("click", () => {
        leafletMap.dragging.enable();
        leafletMap.tap && leafletMap.tap.enable();
        hint.classList.add("hidden");
      });
    }

    L.tileLayer(
      "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png?key=cb1_2ihb_1_a54874c0216c365016f23381",
      {
        attribution:
          '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/attributions">CARTO</a>',
        subdomains: "abcd",
        maxZoom: 19,
      }
    ).addTo(leafletMap);
  } else {
    leafletMap.setView([lat, lon], 15);
    if (flatMarker) leafletMap.removeLayer(flatMarker);
    if (leafletMap._amenityMarkers) {
      leafletMap._amenityMarkers.forEach((m) => leafletMap.removeLayer(m));
    }
  }

  // Pin colours live in CSS (--pin-*), shared with the legend
  const pinIcon = (type) =>
    L.divIcon({
      className: "",
      html: `<div class="pin pin-${type}"></div>`,
      iconSize: [16, 16],
      iconAnchor: [8, 8],
    });

  // Flat marker
  flatMarker = L.marker([lat, lon], { icon: pinIcon("flat") })
    .bindPopup("<strong>Selected flat</strong>")
    .addTo(leafletMap);

  // Amenity markers
  const amenityConfigs = {
    mrt: { label: "MRT" },
    school: { label: "School" },
    hawker: { label: "Hawker" },
    mall: { label: "Mall" },
  };

  leafletMap._amenityMarkers = [];

  if (nearestAmenities) {
    Object.entries(amenityConfigs).forEach(([type, config]) => {
      const amenity = nearestAmenities[type];
      if (!amenity || amenity.lat === null) return;

      const icon = pinIcon(type);

      const marker = L.marker([amenity.lat, amenity.lon], { icon })
        .bindPopup(`<strong>${config.label}</strong><br>${amenity.name}`)
        .addTo(leafletMap);

      leafletMap._amenityMarkers.push(marker);
    });
  }

  // Fit map to show all markers
  const allPoints = [
    [lat, lon],
    ...Object.values(nearestAmenities || {})
      .filter((a) => a && a.lat !== null)
      .map((a) => [a.lat, a.lon]),
  ];
  if (allPoints.length > 1) {
    leafletMap.fitBounds(allPoints, { padding: [30, 30], maxZoom: 16 });
  }
}

async function runPrediction(overridePayload = null) {
  const btn = document.getElementById("predict-btn");
  const btnText = document.getElementById("predict-btn-text");
  const spinner = document.getElementById("predict-spinner");
  const errorDiv = document.getElementById("error-msg");

  errorDiv.classList.add("hidden");
  errorDiv.textContent = "";
  btn.disabled = true;
  btnText.textContent = "Predicting…";
  spinner.classList.remove("hidden");

  try {
    let payload;
    let lat, lon;

    if (overridePayload) {
      payload = { ...lastPayload, ...overridePayload };
      lat = payload.lat;
      lon = payload.lon;
    } else {
      const address = document.getElementById("address").value.trim();
      if (!address) throw new Error("Address is required.");
      // Reuses the lookup the address field started, and fills the form first.
      const place = await commitAddress();
      lat = place.lat;
      lon = place.lon;
      payload = buildPayload(lat, lon);
      lastPayload = payload;
      lastAssumption = assumedCombo();
    }

    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error ${res.status}`);
    }

    const data = await res.json();
    lastPrediction = data;
    displayResults(data, lat, lon, payload);
  } catch (err) {
    errorDiv.textContent = err.message;
    errorDiv.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btnText.textContent = "Predict price";
    spinner.classList.add("hidden");
  }
}

// Under the price, say which layout "Not sure" assumed, while the prediction
// still uses it (moving the floor-area slider changes the assumption).
function renderAssumption(payload) {
  const note = document.getElementById("result-note");
  const a = lastAssumption;
  const holds =
    a && payload.flat_model === a.flat_model && payload.floor_area_sqm === a.floor_area_sqm;
  note.classList.toggle("hidden", !holds);
  if (!holds) return;

  const layout = document.createElement("strong");
  layout.textContent = comboLabel(a);
  const change = document.createElement("button");
  change.type = "button";
  change.className = "link-btn";
  change.id = "change-layout";
  change.textContent = "Change";
  const type = a.flat_type.toLowerCase().replace(" ", "-"); // "4 ROOM" -> "4-room"
  note.replaceChildren(
    "Assumes ", layout, `, the most common ${type} layout in this block. Different layout? `, change
  );
}

function displayResults(data, lat, lon, payload) {
  const factor = currentCPI / baseCPI;
  const price = Math.round(data.predicted_price * factor);
  const lower = Math.round(data.lower_bound * factor);
  const upper = Math.round(data.upper_bound * factor);

  document.getElementById("empty-state").classList.add("hidden");
  document.getElementById("results").classList.remove("hidden");

  animatePrice(price);

  document.getElementById(
    "result-interval"
  ).innerHTML = `80% confidence interval: <strong>SGD ${lower.toLocaleString(
    "en-SG"
  )}</strong> — <strong>SGD ${upper.toLocaleString("en-SG")}</strong>`;

  renderAssumption(payload);

  const warn = document.getElementById("crossing-warning");
  data.quantile_crossing
    ? warn.classList.remove("hidden")
    : warn.classList.add("hidden");

  syncSliders(payload);
  if (data.shap_values) renderSHAP(data.shap_values);
  initOrUpdateMap(lat, lon, data.nearest_amenities);
}

function setSliderFill(el) {
  const min = parseFloat(el.min);
  const max = parseFloat(el.max);
  const p = (parseFloat(el.value) - min) / (max - min);
  el.style.setProperty("--p", Math.min(1, Math.max(0, p)));
}

function syncSliders(payload) {
  const set = (id, valId, val) => {
    const el = document.getElementById(id);
    // Never fight the user's finger: a late response must not move a
    // slider that is being dragged.
    if (el && document.activeElement === el) return;
    if (el) {
      el.value = val;
      setSliderFill(el);
    }
    const label = document.getElementById(valId);
    if (label) label.textContent = val;
  };

  set("slider-floor-area", "val-floor-area", payload.floor_area_sqm);
  set("slider-storey", "val-storey", payload.storey_midpoint);
  set(
    "slider-lease",
    "val-lease",
    payload.remaining_lease_years ??
      remainingLease(payload.lease_commence_date, payload.transaction_year)
  );

  if (lastPrediction && lastPrediction.feature_values) {
    const fv = lastPrediction.feature_values;
    set("slider-mrt", "val-mrt", fv.dist_nearest_mrt.toFixed(2));
    set("slider-cbd", "val-cbd", fv.dist_to_cbd.toFixed(1));
  }
}

function onSliderChange() {
  const fa = document.getElementById("slider-floor-area").value;
  const st = document.getElementById("slider-storey").value;
  const ls = document.getElementById("slider-lease").value;
  const mrt = parseFloat(document.getElementById("slider-mrt").value).toFixed(
    2
  );
  const cbd = parseFloat(document.getElementById("slider-cbd").value).toFixed(
    1
  );

  document.getElementById("val-floor-area").textContent = fa;
  document.getElementById("val-storey").textContent = st;
  document.getElementById("val-lease").textContent = ls;
  document.getElementById("val-mrt").textContent = mrt;
  document.getElementById("val-cbd").textContent = cbd;

  clearTimeout(onSliderChange._timer);
  onSliderChange._timer = setTimeout(() => {
    if (!lastPayload) return;
    runPrediction({
      floor_area_sqm: parseFloat(fa),
      storey_midpoint: parseFloat(st),
      remaining_lease_years: parseFloat(ls),
      feature_overrides: {
        dist_nearest_mrt: parseFloat(mrt),
        dist_to_cbd: parseFloat(cbd),
      },
    });
  }, 400);
}

const HOVER_LABEL = {
  bgcolor: "#0F1923",
  bordercolor: "#0F1923",
  font: { family: CHART.font, size: 13, color: "#ffffff" },
  align: "left",
};

function renderExplorerCharts(townMedians, trendLabels, trendValues) {
  if (!townMedians || !trendLabels || !trendValues) return;

  document.getElementById("town-chart").innerHTML = "";
  document.getElementById("trend-chart").innerHTML = "";

  const isMobile = window.innerWidth < 640;

  const towns = Object.keys(townMedians).sort(
    (a, b) => townMedians[b] - townMedians[a]
  );
  const prices = towns.map((t) => townMedians[t]);
  const maxPrice = Math.max(...prices);

  const axisFont = (size) => ({
    size,
    family: CHART.font,
    color: CHART.muted,
  });

  Plotly.newPlot(
    "town-chart",
    [
      {
        type: "bar",
        x: prices,
        y: towns,
        orientation: "h",
        marker: { color: CHART.teal },
        hovertemplate: "<b>%{y}</b><br>SGD %{x:,.0f}<extra></extra>",
        hoverlabel: HOVER_LABEL,
      },
    ],
    {
      margin: isMobile
        ? { t: 8, b: 60, l: 100, r: 12 }
        : { t: 8, b: 48, l: 148, r: 16 },
      xaxis: {
        range: [0, maxPrice * 1.05],
        tickfont: axisFont(isMobile ? 10 : 12),
        gridcolor: CHART.grid,
        zerolinecolor: CHART.zero,
        tickformat: ",.0f",
        tickangle: isMobile ? -45 : 0,
        title: {
          text: "Median resale price (SGD)",
          font: axisFont(isMobile ? 10 : 12),
        },
      },
      yaxis: {
        tickfont: {
          size: isMobile ? 10 : 12,
          family: CHART.font,
          color: CHART.ink,
        },
        automargin: true,
        ticklabelposition: "outside left",
        ticksuffix: "  ",
      },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      height: isMobile ? 520 : 460,
      font: { family: CHART.font, color: CHART.ink },
      showlegend: false,
      bargap: 0.3,
    },
    { responsive: true, displayModeBar: false }
  );
  Plotly.newPlot(
    "trend-chart",
    [
      {
        type: "scatter",
        mode: "lines",
        x: trendLabels,
        y: trendValues,
        line: {
          color: CHART.teal,
          width: 2.5,
          shape: "spline",
          smoothing: 0.6,
        },
        hovertemplate: "<b>%{x}</b><br>SGD %{y:,.0f}<extra></extra>",
        hoverlabel: HOVER_LABEL,
      },
    ],
    {
      margin: { t: 8, b: 48, l: 80, r: 16 },
      xaxis: {
        tickfont: axisFont(12),
        gridcolor: CHART.grid,
        zerolinecolor: CHART.zero,
      },
      yaxis: {
        tickfont: axisFont(12),
        tickformat: ",.0f",
        gridcolor: CHART.grid,
        zerolinecolor: CHART.zero,
        title: {
          text: "Median resale price (SGD)",
          font: axisFont(12),
        },
      },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      height: 460,
      font: { family: CHART.font, color: CHART.ink },
      showlegend: false,
    },
    { responsive: true, displayModeBar: false }
  );
}

// The nav's hairline only appears once content is scrolling beneath it,
// and the link for the section in view is marked (wayfinding).
function initNav() {
  const nav = document.getElementById("nav");
  const onScroll = () =>
    nav.classList.toggle("is-scrolled", window.scrollY > 8);
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });

  if (!("IntersectionObserver" in window)) return;
  const links = [...nav.querySelectorAll(".nav-links a")];
  const byId = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
  const spy = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        links.forEach((a) => a.removeAttribute("aria-current"));
        byId.get(entry.target.id)?.setAttribute("aria-current", "true");
      });
    },
    { rootMargin: "-45% 0px -50% 0px" }
  );
  byId.forEach((_, id) => {
    const section = document.getElementById(id);
    if (section) spy.observe(section);
  });
}

function initSliders() {
  document.querySelectorAll('input[type="range"]').forEach((el) => {
    setSliderFill(el);
    el.addEventListener("input", () => setSliderFill(el));
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initDropdowns();
  initBlockLookup();
  initNav();
  initSliders();
  fetchMarketData();
  initScrollAnimations();

  const now = new Date();
  const yyyy = now.getFullYear();
  const mm = String(now.getMonth() + 1).padStart(2, "0");
  document.getElementById("transaction_month").value = `${yyyy}-${mm}`;
});
