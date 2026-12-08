import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const CAT_COLORS = {
  email: 0x22d3ee,
  resume: 0x34d399,
  scientific_publication: 0xf59e0b,
};

export class Multimodal3DSpace {
  constructor(container, onSelectDoc, onHover) {
    this.container = container;
    this.onSelectDoc = onSelectDoc;
    this.onHover = onHover;
    this.pickables = [];
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();

    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch (e) {
      container.innerHTML = '<div style="display:grid;place-items:center;height:100%;color:var(--text-muted)">WebGL unavailable.</div>';
      return;
    }

    const w = container.clientWidth || 380;
    const h = container.clientHeight || 420;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 200);
    this.camera.position.set(4.6, 3.4, 5.2);
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.prepend(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.85));

    const grid = new THREE.GridHelper(6, 12, 0x334155, 0x1e293b);
    grid.position.y = -2.2;
    this.scene.add(grid);

    this.group = new THREE.Group();
    this.scene.add(this.group);

    this.renderer.domElement.addEventListener('pointermove', (e) => {
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObjects(this.pickables, false);
      if (hits.length > 0) {
        this.onHover(hits[0].object.userData.label);
        this.renderer.domElement.style.cursor = 'pointer';
      } else {
        this.renderer.domElement.style.cursor = 'grab';
      }
    });

    this.renderer.domElement.addEventListener('click', () => {
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObjects(this.pickables, false);
      if (hits.length > 0) this.onSelectDoc(hits[0].object.userData.docId);
    });

    this.animate();
  }

  renderDocs(docs) {
    if (!this.renderer) return;
    while (this.group.children.length > 0) {
      const o = this.group.children.pop();
      o.geometry?.dispose();
      o.material?.dispose();
    }
    this.pickables = [];

    (docs || []).forEach((d) => {
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.1, 12, 12),
        new THREE.MeshStandardMaterial({ color: CAT_COLORS[d.category] || 0xa78bfa, roughness: 0.35 })
      );
      mesh.position.set(d.xyz[0], d.xyz[1], d.xyz[2]);
      mesh.userData = {
        docId: d.doc_id,
        label: `${d.doc_id} · ${d.category} · ${d.num_boxes} boxes`,
      };
      this.group.add(mesh);
      this.pickables.push(mesh);
    });
  }

  animate() {
    if (!this.renderer) return;
    requestAnimationFrame(() => this.animate());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
