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

let lastPrediction = null;
let lastPayload = null;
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
  const top = data.results[0];
  return {
    lat: parseFloat(top.LATITUDE),
    lon: parseFloat(top.LONGITUDE),
  };
}

function buildPayload(lat, lon) {
  const txMonth = document.getElementById("transaction_month").value;
  if (!txMonth) throw new Error("Transaction month is required.");
  const [txYear, txMonthNum] = txMonth.split("-").map(Number);

  const leaseStart = parseInt(document.getElementById("lease_start").value, 10);
  if (isNaN(leaseStart))
    throw new Error("Lease commencement year is required.");

  const storeyRange = document.getElementById("storey").value;
  if (!storeyRange) throw new Error("Storey range is required.");
  const storey_midpoint = storeyMidpoint(storeyRange);

  const floor_area_sqm = parseFloat(
    document.getElementById("floor_area").value
  );
  if (isNaN(floor_area_sqm)) throw new Error("Floor area is required.");

  const flat_type = document.getElementById("flat_type").value;
  if (!flat_type) throw new Error("Flat type is required.");

  const flat_model = document.getElementById("flat_model").value;
  if (!flat_model) throw new Error("Flat model is required.");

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
      const coords = await geocodeAddress(address);
      lat = coords.lat;
      lon = coords.lon;
      payload = buildPayload(lat, lon);
      lastPayload = payload;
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
  initNav();
  initSliders();
  fetchMarketData();
  initScrollAnimations();

  const now = new Date();
  const yyyy = now.getFullYear();
  const mm = String(now.getMonth() + 1).padStart(2, "0");
  document.getElementById("transaction_month").value = `${yyyy}-${mm}`;
});
