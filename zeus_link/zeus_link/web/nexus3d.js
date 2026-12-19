// Nexus Control - the live 3D robot and the attitude indicator.
//
// Shared by the operator page (/) and the read-only display (/view). Served by
// gui_node.py from this directory, with three.js beside it, so the page works
// on a network with no internet at all.
//
// THE MODEL is the URDF the Pi has installed, built by web_model.py: every
// link's CAD mesh (shrunk) and the kinematic tree. Two copies are drawn:
//   measured   solid: the joint angles and spring deflections the board
//              reads, leaned by the torso tilt pose_view.py chose;
//   commanded  a translucent ghost: the drive targets, springs rigid, torso
//              upright - drawn only while something is commanded (act_target
//              is NaN at idle). Where the two part, a joint is not following.
// Both stand with their lower foot switch on the floor; the board cannot know
// where the robot is in the room, only how it is folded and tilted, so the
// view shows exactly that.

let THREE = null;

export async function loadThree(key) {
  if (!THREE) THREE = await import("/static/three.module.min.js?key=" + encodeURIComponent(key));
  return THREE;
}

// ---- the model file (web_model.py, format NXM1) -----------------------------

async function fetchModel(key, onWait) {
  for (let i = 0; ; i++) {
    const r = await fetch("/static/model.bin?key=" + encodeURIComponent(key));
    if (r.ok) return r.arrayBuffer();
    if (r.status !== 503 || i > 120) throw new Error("model: HTTP " + r.status + " " + (await r.text()));
    onWait && onWait(await r.text());              // still being built on the Pi
    await new Promise(res => setTimeout(res, 1000));
  }
}

function parseModel(buf) {
  const dv = new DataView(buf);
  const magic = String.fromCharCode(...new Uint8Array(buf, 0, 4));
  if (magic !== "NXM1") throw new Error("model: not NXM1");
  const n = dv.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  return { header, data: buf.slice(8 + n) };
}

// ---- looks ---------------------------------------------------------------

// Materials by what a link IS, from its name: dark actuators, bright
// aluminium brackets, the springs in the one warm colour so the series-
// elastic parts are easy to find.
function materialFor(link) {
  const m = (color, metalness, roughness) =>
    new THREE.MeshStandardMaterial({ color, metalness, roughness, flatShading: true });
  if (/spring/.test(link)) return m(0xe58a3c, 0.25, 0.45);
  if (/motor/.test(link)) return m(0x30363d, 0.55, 0.5);
  if (/foot/.test(link)) return m(0x454c54, 0.3, 0.7);
  if (/bracket/.test(link)) return m(0xb8c2cc, 0.6, 0.32);
  if (/imu/.test(link)) return m(0x2f6fa8, 0.2, 0.5);
  return m(0x8e9aa6, 0.45, 0.42);                  // torso, plate, PDB
}

// The ghost: a faint shell plus the parts' outline edges. Not a wireframe -
// every triangle drawn turned the whole robot into blue noise and hid the
// measured one inside it.
const GHOST = () => new THREE.MeshBasicMaterial({
  color: 0x5ab4e5, transparent: true, opacity: 0.10, depthWrite: false });
const GHOST_EDGE = () => new THREE.LineBasicMaterial({
  color: 0x7cc6ef, transparent: true, opacity: 0.55, depthWrite: false });
const edgesOf = new WeakMap();
const edges = g => edgesOf.get(g) || (edgesOf.set(g, new THREE.EdgesGeometry(g, 40)), edgesOf.get(g));

// ---- one robot -------------------------------------------------------------

class Robot {
  constructor(header, geoms, solid) {
    this.root = new THREE.Group();
    this.joint = {};                               // name -> {group, axis}
    this.frame = {};                               // link name -> Group
    const linkGroup = name => {
      if (!this.frame[name]) {
        const g = new THREE.Group();
        for (const g3 of geoms[name] || []) {
          if (solid) {
            const mesh = new THREE.Mesh(g3, materialFor(name));
            mesh.castShadow = true;
            g.add(mesh);
          } else {
            g.add(new THREE.Mesh(g3, GHOST()));
            g.add(new THREE.LineSegments(edges(g3), GHOST_EDGE()));
          }
        }
        this.frame[name] = g;
      }
      return this.frame[name];
    };
    this.root.add(linkGroup(header.root));
    // URDF joints in file order are not parents-first; attach once the parent exists.
    let pending = header.joints.slice();
    while (pending.length) {
      const next = pending.filter(j => !this.frame[j.parent]);
      for (const j of pending.filter(j => this.frame[j.parent])) {
        const origin = new THREE.Group();
        origin.position.set(...j.xyz);
        origin.rotation.copy(new THREE.Euler(j.rpy[0], j.rpy[1], j.rpy[2], "ZYX"));
        const move = new THREE.Group();
        origin.add(move);
        move.add(linkGroup(j.child));
        this.frame[j.parent].add(origin);
        if (j.type === "revolute" || j.type === "continuous")
          this.joint[j.name] = { group: move, axis: new THREE.Vector3(...j.axis).normalize() };
      }
      if (next.length === pending.length) break;   // not a tree: draw what attaches
      pending = next;
    }
    this._q = new THREE.Quaternion();
    this._v = new THREE.Vector3();
  }

  set(angles, pitchDeg, rollDeg) {
    for (const name in this.joint) {
      const j = this.joint[name], a = angles[name];
      j.group.quaternion.setFromAxisAngle(j.axis, Number.isFinite(a) ? a : 0);
    }
    // base_link: x forward, y left, z up; pitch positive nose DOWN is a
    // positive turn about y, roll positive about x (tilt.py's convention).
    this.root.rotation.set(rollDeg * Math.PI / 180, pitchDeg * Math.PI / 180, 0, "ZYX");
    this.root.position.set(0, 0, 0);
    this.root.parent.updateMatrixWorld(true);
    // Lower foot switch on the floor.
    const z = ["left_contact", "right_contact"].filter(n => this.frame[n]).map(n => {
      this.frame[n].getWorldPosition(this._v);
      return this.root.parent.worldToLocal(this._v).z;
    });
    if (z.length) this.root.position.z = -Math.min(...z);
    this.root.parent.updateMatrixWorld(true);
  }

  footXY(name) {
    const f = this.frame[name];
    if (!f) return null;
    f.getWorldPosition(this._v);
    const p = this.root.parent.worldToLocal(this._v);
    return [p.x, p.y];
  }
}

// ---- the view ---------------------------------------------------------------

const JOINTS = ["left_hip_pitch", "left_hip_roll", "left_knee_pitch", "left_ankle_pitch",
  "right_hip_pitch", "right_hip_roll", "right_knee_pitch", "right_ankle_pitch"];
const SPRINGS = ["left_hip_pitch", "left_knee_pitch", "right_hip_pitch", "right_knee_pitch"];

export class RobotView {
  // el: a positioned container; the canvas fills it.
  constructor(el, { autoRotate = false, onStatus = null } = {}) {
    this.el = el;
    this.autoRotate = autoRotate;
    this.onStatus = onStatus || (() => {});
    this.target = null;                           // latest frame from /pose
    this.cur = null;                              // smoothed copy actually drawn
    this.last = performance.now();
    this.idleSince = 0;
  }

  async init(key) {
    await loadThree(key);
    this.onStatus("loading the robot model…");
    const { header, data } = parseModel(await fetchModel(key, msg => this.onStatus(msg)));
    const geoms = {};
    for (const [link, parts] of Object.entries(header.links)) {
      geoms[link] = parts.map(p => {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(data, p.pos[0], p.pos[1]), 3));
        g.setIndex(new THREE.BufferAttribute(new Uint32Array(data, p.idx[0], p.idx[1]), 1));
        g.computeVertexNormals();
        return g;
      });
    }

    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    r.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFSoftShadowMap;
    r.outputColorSpace = THREE.SRGBColorSpace;
    this.el.appendChild(r.domElement);
    r.domElement.style.cssText = "position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none";

    const scene = this.scene = new THREE.Scene();
    scene.fog = new THREE.Fog(0x0a0e13, 2.6, 6.5);
    const cam = this.camera = new THREE.PerspectiveCamera(32, 1, 0.05, 50);

    scene.add(new THREE.HemisphereLight(0xcfe3ff, 0x1a1f26, 1.1));
    const key_ = new THREE.DirectionalLight(0xffffff, 2.2);
    key_.position.set(1.6, 3.2, 2.0);
    key_.castShadow = true;
    key_.shadow.mapSize.set(2048, 2048);
    Object.assign(key_.shadow.camera, { left: -1, right: 1, top: 1, bottom: -1, near: 0.5, far: 8 });
    scene.add(key_);
    const rim = new THREE.DirectionalLight(0x5ab4e5, 1.4);
    rim.position.set(-2.0, 1.5, -2.5);
    scene.add(rim);

    // The world is z-up like the URDF; three.js is y-up.
    const world = this.world = new THREE.Group();
    world.rotation.x = -Math.PI / 2;
    scene.add(world);

    const grid = new THREE.GridHelper(8, 80, 0x2b3a48, 0x18222c);
    grid.rotation.x = Math.PI / 2;
    world.add(grid);
    const shadow = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.ShadowMaterial({ opacity: 0.45 }));
    shadow.receiveShadow = true;
    shadow.position.z = 0.0005;
    world.add(shadow);

    // Foot switches: a disc on the floor under each sole, lit while pressed.
    this.pads = ["left_contact", "right_contact"].map(() => {
      const m = new THREE.Mesh(new THREE.RingGeometry(0.035, 0.06, 40),
        new THREE.MeshBasicMaterial({ color: 0x3fb27f, transparent: true, opacity: 0.9, depthWrite: false }));
      m.position.z = 0.002;
      world.add(m);
      return m;
    });

    this.real = new Robot(header, geoms, true);
    this.ghost = new Robot(header, geoms, false);
    world.add(this.real.root);
    world.add(this.ghost.root);
    this.ghost.root.visible = false;

    // Camera on a sphere around the robot's middle: drag to turn, wheel to zoom.
    this.orbit = { az: 0.9, el: 0.16, dist: 2.15, ty: 0.42 };
    this._controls();
    new ResizeObserver(() => this._resize()).observe(this.el);
    this._resize();
    this.onStatus("");
    const loop = t => { this._frame(t); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
    return this;
  }

  _controls() {
    const c = this.renderer.domElement;
    let drag = null;
    c.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId); this.idleSince = performance.now(); });
    c.addEventListener("pointermove", e => {
      if (!drag) return;
      this.orbit.az -= (e.clientX - drag[0]) * 0.008;
      this.orbit.el = Math.max(-0.1, Math.min(1.35, this.orbit.el + (e.clientY - drag[1]) * 0.006));
      drag = [e.clientX, e.clientY];
      this.idleSince = performance.now();
    });
    c.addEventListener("pointerup", () => { drag = null; });
    c.addEventListener("wheel", e => {
      e.preventDefault();
      this.orbit.dist = Math.max(0.9, Math.min(5, this.orbit.dist * Math.exp(e.deltaY * 0.001)));
      this.idleSince = performance.now();
    }, { passive: false });
    c.addEventListener("dblclick", () => Object.assign(this.orbit, { az: 0.9, el: 0.16, dist: 2.15 }));
  }

  _resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  // A frame from /pose: {q, t, s, c, tilt, src}.
  push(frame) { this.target = frame; }

  _frame(t) {
    const dt = Math.min(0.1, (t - this.last) / 1000);
    this.last = t;
    if (this.autoRotate && t - this.idleSince > 4000) this.orbit.az += dt * 0.12;
    const o = this.orbit;
    this.camera.position.set(o.dist * Math.cos(o.el) * Math.sin(o.az), o.ty + o.dist * Math.sin(o.el),
      o.dist * Math.cos(o.el) * Math.cos(o.az));
    this.camera.lookAt(0, o.ty, 0);

    const T = this.target;
    if (T) {
      // Smooth toward the latest frame (frames come at 25 Hz, the screen at 60).
      const k = 1 - Math.exp(-dt / 0.045);
      const lerp = (a, b) => (Number.isFinite(a) && Number.isFinite(b)) ? a + (b - a) * k : b;
      const C = this.cur || (this.cur = JSON.parse(JSON.stringify(T)));
      for (const f of ["q", "t", "s", "tilt"])
        C[f] = (T[f] || []).map((v, i) => lerp(C[f] && C[f][i], v));
      C.c = T.c;

      const real = {}, cmd = {};
      JOINTS.forEach((n, i) => { real[n] = C.q[i]; cmd[n] = Number.isFinite(C.t[i]) ? C.t[i] : C.q[i]; });
      SPRINGS.forEach((n, i) => { real[n + "_spring"] = C.s[i]; });
      this.real.set(real, C.tilt[0] || 0, C.tilt[1] || 0);
      const commanded = (T.t || []).some(v => v !== null && Number.isFinite(v));
      this.ghost.root.visible = commanded;
      if (commanded) this.ghost.set(cmd, 0, 0);
      ["left_contact", "right_contact"].forEach((n, i) => {
        const xy = this.real.footXY(n), pad = this.pads[i];
        if (xy) pad.position.set(xy[0], xy[1], 0.002);
        pad.material.color.set(C.c && C.c[i] ? 0x3fb27f : 0x3a4652);
        pad.material.opacity = C.c && C.c[i] ? 0.95 : 0.5;
      });
    }
    this.renderer.render(this.scene, this.camera);
  }
}

// ---- attitude indicator ------------------------------------------------------
//
// An aircraft-style horizon for the torso. Pitch positive nose DOWN shows more
// ground (the horizon rises); roll positive is about the forward axis, the
// right side going down, which turns the horizon the way a cockpit's does.
// The two ladder rungs at +/-limit and the matching bank ticks are the walk
// check's limit (RELEASE_TILT_DEG, 3 deg): inside them, the robot may walk.

export function drawHorizon(canvas, pitch, roll, limit = 3, live = true) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== W * dpr || canvas.height !== H * dpr) { canvas.width = W * dpr; canvas.height = H * dpr; }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const cx = W / 2, cy = H / 2, R = Math.min(W, H) / 2 - 4;
  const ppd = R / 14;                               // pixels per degree: +/-14 deg visible
  const css = n => getComputedStyle(canvas).getPropertyValue(n).trim();
  const p = Number.isFinite(pitch) ? pitch : 0, r = Number.isFinite(roll) ? roll : 0;
  const ok = live && Math.hypot(p, r) <= limit;

  g.clearRect(0, 0, W, H);
  g.save();
  g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI); g.clip();
  g.translate(cx, cy);
  g.rotate(-r * Math.PI / 180);
  g.translate(0, -p * ppd);
  g.fillStyle = css("--sky") || "#16324a"; g.fillRect(-2 * R, -4 * R, 4 * R, 4 * R);
  g.fillStyle = css("--ground") || "#2a2118"; g.fillRect(-2 * R, 0, 4 * R, 4 * R);
  g.strokeStyle = "#e8eef3"; g.lineWidth = 2;
  g.beginPath(); g.moveTo(-2 * R, 0); g.lineTo(2 * R, 0); g.stroke();
  g.font = "600 10px ui-monospace,Menlo,monospace"; g.textBaseline = "middle";
  for (let d = -20; d <= 20; d += 5) {
    if (!d) continue;
    const y = -d * ppd, w = d % 10 ? R * 0.18 : R * 0.32;
    g.strokeStyle = "rgba(232,238,243,.7)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(-w, y); g.lineTo(w, y); g.stroke();
    g.fillStyle = "rgba(232,238,243,.75)"; g.fillText(String(Math.abs(d)), w + 4, y);
  }
  // walk limit rungs
  g.strokeStyle = css("--warn") || "#e0a83a"; g.lineWidth = 1.5; g.setLineDash([4, 3]);
  for (const d of [-limit, limit]) { g.beginPath(); g.moveTo(-R * 0.5, -d * ppd); g.lineTo(R * 0.5, -d * ppd); g.stroke(); }
  g.setLineDash([]);
  g.restore();

  // bank scale, fixed to the frame
  g.save(); g.translate(cx, cy);
  g.strokeStyle = "rgba(232,238,243,.85)"; g.lineWidth = 1.5;
  for (const d of [-30, -20, -10, 10, 20, 30]) {
    const a = (d - 90) * Math.PI / 180;
    g.beginPath(); g.moveTo(Math.cos(a) * R, Math.sin(a) * R); g.lineTo(Math.cos(a) * (R - (d % 30 ? 7 : 12)), Math.sin(a) * (R - (d % 30 ? 7 : 12))); g.stroke();
  }
  g.strokeStyle = css("--warn") || "#e0a83a";
  for (const d of [-limit, limit]) {
    const a = (d - 90) * Math.PI / 180;
    g.beginPath(); g.moveTo(Math.cos(a) * R, Math.sin(a) * R); g.lineTo(Math.cos(a) * (R - 10), Math.sin(a) * (R - 10)); g.stroke();
  }
  // bank pointer, turns with the horizon
  g.rotate(-r * Math.PI / 180);
  g.fillStyle = ok ? (css("--ok") || "#3fb27f") : (css("--warn") || "#e0a83a");
  g.beginPath(); g.moveTo(0, -R + 2); g.lineTo(-7, -R + 14); g.lineTo(7, -R + 14); g.closePath(); g.fill();
  g.restore();

  // the robot's own reference mark, fixed
  g.strokeStyle = ok ? (css("--ok") || "#3fb27f") : (css("--warn") || "#e0a83a"); g.lineWidth = 3; g.lineCap = "round";
  g.beginPath(); g.moveTo(cx - R * 0.42, cy); g.lineTo(cx - R * 0.14, cy); g.lineTo(cx - R * 0.07, cy + 8);
  g.moveTo(cx + R * 0.42, cy); g.lineTo(cx + R * 0.14, cy); g.lineTo(cx + R * 0.07, cy + 8); g.stroke();
  g.beginPath(); g.arc(cx, cy, 2.5, 0, 2 * Math.PI); g.stroke();
  // rim
  g.strokeStyle = css("--line") || "#1e2833"; g.lineWidth = 3;
  g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI); g.stroke();
  if (!live) {
    g.fillStyle = "rgba(10,14,19,.65)"; g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI); g.fill();
    g.fillStyle = "#e8eef3"; g.font = "600 12px ui-monospace,Menlo,monospace"; g.textAlign = "center";
    g.fillText("NO TILT", cx, cy); g.textAlign = "start";
  }
}

// The /pose stream, reconnecting by itself.
export function poseStream(key, onFrame) {
  const es = new EventSource("/pose?key=" + encodeURIComponent(key));
  es.onmessage = m => { try { onFrame(JSON.parse(m.data)); } catch (e) { /* skip a bad frame */ } };
  return es;
}
