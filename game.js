import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

// ============================================================
// CONFIGURATION
// ============================================================
const CONFIG = {
    water: {
        size: 400,
        segments: 256,
        depth: -80,
    },
    diver: {
        startPos: new THREE.Vector3(0, -8, 0),
        swimSpeed: 1.2,
    },
    camera: {
        distance: 12,
        height: 2,
    },
    fog: {
        near: 5,
        far: 120,
        color: 0x0a3d5c,
    },
    caustics: {
        size: 200,
    },
};

// ============================================================
// SHADER CODE
// ============================================================

// Water surface vertex shader
const waterVertexShader = `
    uniform float uTime;
    uniform float uWaveHeight;
    varying vec2 vUv;
    varying vec3 vWorldPosition;
    varying vec3 vNormal;
    varying float vWaveHeight;

    // Simplex noise functions
    vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
    vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
    vec4 permute(vec4 x) { return mod289(((x*34.0)+1.0)*x); }
    vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

    float snoise(vec3 v) {
        const vec2 C = vec2(1.0/6.0, 1.0/3.0);
        const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);
        vec3 i = floor(v + dot(v, C.yyy));
        vec3 x0 = v - i + dot(i, C.xxx);
        vec3 g = step(x0.yzx, x0.xyz);
        vec3 l = 1.0 - g;
        vec3 i1 = min(g.xyz, l.zxy);
        vec3 i2 = max(g.xyz, l.zxy);
        vec3 x1 = x0 - i1 + C.xxx;
        vec3 x2 = x0 - i2 + C.yyy;
        vec3 x3 = x0 - D.yyy;
        i = mod289(i);
        vec4 p = permute(permute(permute(
            i.z + vec4(0.0, i1.z, i2.z, 1.0))
          + i.y + vec4(0.0, i1.y, i2.y, 1.0))
          + i.x + vec4(0.0, i1.x, i2.x, 1.0));
        float n_ = 0.142857142857;
        vec3 ns = n_ * D.wyz - D.xzx;
        vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
        vec4 x_ = floor(j * ns.z);
        vec4 y_ = floor(j - 7.0 * x_);
        vec4 x = x_ * ns.x + ns.yyyy;
        vec4 y = y_ * ns.x + ns.yyyy;
        vec4 h = 1.0 - abs(x) - abs(y);
        vec4 b0 = vec4(x.xy, y.xy);
        vec4 b1 = vec4(x.zw, y.zw);
        vec4 s0 = floor(b0)*2.0 + 1.0;
        vec4 s1 = floor(b1)*2.0 + 1.0;
        vec4 sh = -step(h, vec4(0.0));
        vec4 a0 = b0.xzyw + s0.xzyw*sh.xxyy;
        vec4 a1 = b1.xzyw + s1.xzyw*sh.zzww;
        vec3 p0 = vec3(a0.xy, h.x);
        vec3 p1 = vec3(a0.zw, h.y);
        vec3 p2 = vec3(a1.xy, h.z);
        vec3 p3 = vec3(a1.zw, h.w);
        vec4 norm = taylorInvSqrt(vec4(dot(p0,p0), dot(p1,p1), dot(p2,p2), dot(p3,p3)));
        p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
        vec4 m = max(0.6 - vec4(dot(x0,x0), dot(x1,x1), dot(x2,x2), dot(x3,x3)), 0.0);
        m = m * m;
        return 42.0 * dot(m*m, vec4(dot(p0,x0), dot(p1,x1), dot(p2,x2), dot(p3,x3)));
    }

    float getWaveHeight(vec3 pos) {
        float t = uTime * 0.3;
        float wave = 0.0;
        wave += snoise(vec3(pos.x * 0.03, pos.z * 0.03, t * 0.5)) * 2.0;
        wave += snoise(vec3(pos.x * 0.06 + 10.0, pos.z * 0.06, t * 0.7)) * 1.0;
        wave += snoise(vec3(pos.x * 0.12 + 20.0, pos.z * 0.12, t * 1.0)) * 0.5;
        wave += snoise(vec3(pos.x * 0.25 + 30.0, pos.z * 0.25, t * 1.3)) * 0.25;
        wave += sin(pos.x * 0.05 + t * 0.8) * cos(pos.z * 0.04 + t * 0.6) * 1.5;
        return wave * uWaveHeight;
    }

    void main() {
        vUv = uv;
        vec3 pos = position;
        float h = getWaveHeight(pos);
        pos.y += h;
        vWaveHeight = h;

        // Calculate normal from wave derivatives
        float eps = 0.5;
        float hx = getWaveHeight(position + vec3(eps, 0.0, 0.0)) - getWaveHeight(position - vec3(eps, 0.0, 0.0));
        float hz = getWaveHeight(position + vec3(0.0, 0.0, eps)) - getWaveHeight(position - vec3(0.0, 0.0, eps));
        vec3 n = normalize(vec3(-hx / (2.0 * eps), 1.0, -hz / (2.0 * eps)));
        vNormal = normalize(normalMatrix * n);

        vec4 worldPos = modelMatrix * vec4(pos, 1.0);
        vWorldPosition = worldPos.xyz;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
    }
`;

// Water surface fragment shader
const waterFragmentShader = `
    uniform float uTime;
    uniform vec3 uSunDirection;
    uniform vec3 uWaterColor;
    uniform vec3 uDeepColor;
    uniform vec3 uSkyColor;
    uniform vec3 uCameraPosition;
    uniform sampler2D uEnvMap;

    varying vec2 vUv;
    varying vec3 vWorldPosition;
    varying vec3 vNormal;
    varying float vWaveHeight;

    void main() {
        vec3 viewDir = normalize(uCameraPosition - vWorldPosition);
        vec3 normal = normalize(vNormal);

        // Fresnel effect
        float fresnel = pow(1.0 - max(dot(viewDir, normal), 0.0), 4.0);
        fresnel = mix(0.04, 1.0, fresnel);

        // Specular reflection (sun)
        vec3 halfDir = normalize(viewDir + uSunDirection);
        float spec = pow(max(dot(normal, halfDir), 0.0), 256.0);
        vec3 specular = vec3(1.0, 0.95, 0.8) * spec * 3.0;

        // Secondary broader specular
        float spec2 = pow(max(dot(normal, halfDir), 0.0), 32.0);
        specular += vec3(0.8, 0.9, 1.0) * spec2 * 0.3;

        // Water color blend based on depth/angle
        vec3 surfaceColor = mix(uWaterColor, uDeepColor, 0.3 + vWaveHeight * 0.1);

        // Sky reflection (simplified)
        vec3 reflectDir = reflect(-viewDir, normal);
        float skyFactor = max(reflectDir.y, 0.0);
        vec3 skyReflection = mix(vec3(0.15, 0.35, 0.5), uSkyColor, skyFactor);

        // Combine
        vec3 color = mix(surfaceColor, skyReflection, fresnel * 0.7);
        color += specular;

        // Subsurface scattering approximation
        float sss = pow(max(dot(viewDir, -uSunDirection), 0.0), 4.0);
        color += vec3(0.0, 0.6, 0.5) * sss * 0.15;

        // Foam on wave peaks
        float foam = smoothstep(0.6, 1.2, vWaveHeight);
        color = mix(color, vec3(0.85, 0.92, 0.95), foam * 0.4);

        // Tone mapping
        color = color / (color + vec3(1.0));

        gl_FragColor = vec4(color, 0.92);
    }
`;

// Underwater caustics shader
const causticsVertexShader = `
    varying vec2 vUv;
    void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
`;

const causticsFragmentShader = `
    uniform float uTime;
    uniform float uIntensity;
    varying vec2 vUv;

    // Voronoi-based caustics
    vec2 hash22(vec2 p) {
        vec3 p3 = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973));
        p3 += dot(p3, p3.yzx+33.33);
        return fract((p3.xx+p3.yz)*p3.zy);
    }

    float voronoi(vec2 x, float t) {
        vec2 n = floor(x);
        vec2 f = fract(x);
        float md = 8.0;
        for(int j = -1; j <= 1; j++) {
            for(int i = -1; i <= 1; i++) {
                vec2 g = vec2(float(i), float(j));
                vec2 o = hash22(n + g);
                o = 0.5 + 0.5 * sin(t * 0.7 + 6.2831 * o);
                vec2 r = g + o - f;
                float d = dot(r, r);
                md = min(md, d);
            }
        }
        return md;
    }

    float caustics(vec2 uv, float time) {
        float v1 = voronoi(uv * 3.0, time);
        float v2 = voronoi(uv * 3.0 + 1.7, time * 1.3);
        float c = pow(v1 * v2, 0.8);
        c = 1.0 - pow(c, 0.3);
        return c * c;
    }

    void main() {
        float c = caustics(vUv * 8.0, uTime);
        c *= uIntensity;
        gl_FragColor = vec4(vec3(c * 0.4, c * 0.7, c * 0.9), c * 0.6);
    }
`;

// Underwater god rays shader
const godRaysVertexShader = `
    varying vec2 vUv;
    varying vec3 vWorldPos;
    void main() {
        vUv = uv;
        vWorldPos = (modelMatrix * vec4(position, 1.0)).xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
`;

const godRaysFragmentShader = `
    uniform float uTime;
    uniform float uIntensity;
    varying vec2 vUv;
    varying vec3 vWorldPos;

    float hash(float n) { return fract(sin(n) * 43758.5453123); }

    void main() {
        float rays = 0.0;
        float x = vWorldPos.x;
        float z = vWorldPos.z;

        // Multiple overlapping light shafts
        for(int i = 0; i < 5; i++) {
            float fi = float(i);
            float offset = hash(fi) * 100.0;
            float speed = 0.1 + hash(fi + 1.0) * 0.15;
            float width = 3.0 + hash(fi + 2.0) * 8.0;
            float angle = hash(fi + 3.0) * 3.14159;

            float coord = x * cos(angle) + z * sin(angle);
            float ray = sin(coord / width + uTime * speed + offset);
            ray = pow(max(ray, 0.0), 3.0);
            ray *= (0.3 + hash(fi + 4.0) * 0.7);
            rays += ray;
        }

        rays /= 5.0;
        rays *= uIntensity;

        // Fade with depth
        float depthFade = smoothstep(-60.0, -2.0, vWorldPos.y);
        rays *= depthFade;

        vec3 color = vec3(0.2, 0.6, 0.8) * rays;
        gl_FragColor = vec4(color, rays * 0.4);
    }
`;

// Post-processing underwater shader
const underwaterShader = {
    uniforms: {
        tDiffuse: { value: null },
        uTime: { value: 0 },
        uUnderwaterAmount: { value: 0 },
    },
    vertexShader: `
        varying vec2 vUv;
        void main() {
            vUv = uv;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
    fragmentShader: `
        uniform sampler2D tDiffuse;
        uniform float uTime;
        uniform float uUnderwaterAmount;
        varying vec2 vUv;

        void main() {
            vec2 uv = vUv;

            // Subtle distortion underwater
            float distortion = uUnderwaterAmount * 0.003;
            uv.x += sin(uv.y * 15.0 + uTime * 1.5) * distortion;
            uv.y += cos(uv.x * 12.0 + uTime * 1.2) * distortion;

            vec4 color = texture2D(tDiffuse, uv);

            // Chromatic aberration underwater
            float ca = uUnderwaterAmount * 0.002;
            float r = texture2D(tDiffuse, uv + vec2(ca, 0.0)).r;
            float g = color.g;
            float b = texture2D(tDiffuse, uv - vec2(ca, 0.0)).b;
            color.rgb = vec3(r, g, b);

            // Underwater color tint
            vec3 underwaterTint = vec3(0.1, 0.4, 0.6);
            color.rgb = mix(color.rgb, color.rgb * underwaterTint * 2.5, uUnderwaterAmount * 0.3);

            // Vignette
            float vignette = 1.0 - smoothstep(0.4, 1.2, length(vUv - 0.5) * 1.5);
            color.rgb *= mix(1.0, vignette, 0.4 + uUnderwaterAmount * 0.3);

            gl_FragColor = color;
        }
    `,
};

// ============================================================
// MAIN GAME CLASS
// ============================================================
class DeepBlueGame {
    constructor() {
        this.clock = new THREE.Clock();
        this.time = 0;
        this.diverPath = [];
        this.diverPathIndex = 0;
        this.loadingProgress = 0;

        this.init();
    }

    async init() {
        this.updateLoading(10);
        this.setupRenderer();
        this.setupScene();
        this.updateLoading(20);
        this.setupCamera();
        this.setupLights();
        this.updateLoading(30);
        this.createWaterSurface();
        this.updateLoading(40);
        this.createSeaFloor();
        this.updateLoading(50);
        this.createDiver();
        this.updateLoading(60);
        this.createUnderwaterEnvironment();
        this.updateLoading(70);
        this.createCaustics();
        this.updateLoading(80);
        this.createParticles();
        this.updateLoading(85);
        this.createBubbles();
        this.updateLoading(90);
        this.setupPostProcessing();
        this.generateDiverPath();
        this.updateLoading(95);
        this.setupEventListeners();
        this.updateLoading(100);

        setTimeout(() => {
            document.getElementById('loading-screen').classList.add('fade-out');
            setTimeout(() => {
                document.getElementById('loading-screen').style.display = 'none';
            }, 1500);
        }, 800);

        this.animate();
    }

    updateLoading(progress) {
        this.loadingProgress = progress;
        const bar = document.getElementById('loader-bar');
        if (bar) bar.style.width = progress + '%';
    }

    setupRenderer() {
        this.renderer = new THREE.WebGLRenderer({
            antialias: true,
            alpha: false,
            powerPreference: 'high-performance',
        });
        this.renderer.setSize(window.innerWidth, window.innerHeight);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
        this.renderer.toneMappingExposure = 1.0;
        this.renderer.shadowMap.enabled = true;
        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        document.body.appendChild(this.renderer.domElement);
    }

    setupScene() {
        this.scene = new THREE.Scene();
        this.scene.fog = new THREE.FogExp2(CONFIG.fog.color, 0.012);
        this.scene.background = new THREE.Color(0x0a3d5c);
    }

    setupCamera() {
        this.camera = new THREE.PerspectiveCamera(
            60,
            window.innerWidth / window.innerHeight,
            0.1,
            500
        );
        this.camera.position.set(15, -5, 15);
        this.camera.lookAt(0, -8, 0);
    }

    setupLights() {
        // Ambient light (underwater ambiance)
        const ambient = new THREE.AmbientLight(0x1a4a6a, 0.6);
        this.scene.add(ambient);

        // Main directional light (sun through water)
        this.sunLight = new THREE.DirectionalLight(0x88ccff, 2.0);
        this.sunLight.position.set(30, 50, 20);
        this.sunLight.castShadow = true;
        this.sunLight.shadow.mapSize.width = 2048;
        this.sunLight.shadow.mapSize.height = 2048;
        this.sunLight.shadow.camera.near = 0.5;
        this.sunLight.shadow.camera.far = 200;
        this.sunLight.shadow.camera.left = -60;
        this.sunLight.shadow.camera.right = 60;
        this.sunLight.shadow.camera.top = 60;
        this.sunLight.shadow.camera.bottom = -60;
        this.sunLight.shadow.bias = -0.001;
        this.scene.add(this.sunLight);

        // Secondary light for fill
        const fillLight = new THREE.DirectionalLight(0x4488aa, 0.5);
        fillLight.position.set(-20, 30, -10);
        this.scene.add(fillLight);

        // Point light following diver (subtle glow)
        this.diverLight = new THREE.PointLight(0x66aacc, 1.0, 25, 2);
        this.scene.add(this.diverLight);

        // Hemisphere light for general underwater ambiance
        const hemiLight = new THREE.HemisphereLight(0x4488bb, 0x0a2233, 0.4);
        this.scene.add(hemiLight);
    }

    createWaterSurface() {
        const geometry = new THREE.PlaneGeometry(
            CONFIG.water.size,
            CONFIG.water.size,
            CONFIG.water.segments,
            CONFIG.water.segments
        );
        geometry.rotateX(-Math.PI / 2);

        this.waterMaterial = new THREE.ShaderMaterial({
            vertexShader: waterVertexShader,
            fragmentShader: waterFragmentShader,
            uniforms: {
                uTime: { value: 0 },
                uWaveHeight: { value: 1.0 },
                uSunDirection: { value: new THREE.Vector3(0.5, 0.8, 0.3).normalize() },
                uWaterColor: { value: new THREE.Color(0x0066aa) },
                uDeepColor: { value: new THREE.Color(0x003366) },
                uSkyColor: { value: new THREE.Color(0x87ceeb) },
                uCameraPosition: { value: this.camera.position },
            },
            transparent: true,
            side: THREE.DoubleSide,
            depthWrite: false,
        });

        this.waterSurface = new THREE.Mesh(geometry, this.waterMaterial);
        this.waterSurface.position.y = 0;
        this.waterSurface.renderOrder = 10;
        this.scene.add(this.waterSurface);
    }

    createSeaFloor() {
        // Main sea floor
        const floorGeometry = new THREE.PlaneGeometry(300, 300, 128, 128);
        floorGeometry.rotateX(-Math.PI / 2);

        // Deform the floor with some terrain
        const positions = floorGeometry.attributes.position;
        for (let i = 0; i < positions.count; i++) {
            const x = positions.getX(i);
            const z = positions.getZ(i);
            let y = 0;
            y += Math.sin(x * 0.02) * Math.cos(z * 0.03) * 5;
            y += Math.sin(x * 0.05 + 1.0) * Math.cos(z * 0.04 + 2.0) * 3;
            y += Math.sin(x * 0.1 + 3.0) * Math.sin(z * 0.08) * 1.5;
            y += (Math.random() - 0.5) * 0.8;
            positions.setY(i, y);
        }
        floorGeometry.computeVertexNormals();

        const floorMaterial = new THREE.MeshStandardMaterial({
            color: 0x2a4a3a,
            roughness: 0.9,
            metalness: 0.1,
            flatShading: false,
        });

        const floor = new THREE.Mesh(floorGeometry, floorMaterial);
        floor.position.y = CONFIG.water.depth;
        floor.receiveShadow = true;
        this.scene.add(floor);

        // Sand patches
        this.createSandPatches();
    }

    createSandPatches() {
        const sandMaterial = new THREE.MeshStandardMaterial({
            color: 0x8b7d5e,
            roughness: 0.95,
            metalness: 0.0,
        });

        for (let i = 0; i < 15; i++) {
            const size = 5 + Math.random() * 20;
            const geo = new THREE.CircleGeometry(size, 16);
            geo.rotateX(-Math.PI / 2);
            const patch = new THREE.Mesh(geo, sandMaterial);
            patch.position.set(
                (Math.random() - 0.5) * 200,
                CONFIG.water.depth + 0.1 + Math.random() * 3,
                (Math.random() - 0.5) * 200
            );
            patch.receiveShadow = true;
            this.scene.add(patch);
        }
    }

    createDiver() {
        this.diverGroup = new THREE.Group();

        // Materials
        const suitMaterial = new THREE.MeshStandardMaterial({
            color: 0x1a1a1a,
            roughness: 0.4,
            metalness: 0.2,
        });
        const suitAccent = new THREE.MeshStandardMaterial({
            color: 0x2266cc,
            roughness: 0.3,
            metalness: 0.3,
        });
        const skinMaterial = new THREE.MeshStandardMaterial({
            color: 0xd4a574,
            roughness: 0.6,
            metalness: 0.0,
        });
        const maskMaterial = new THREE.MeshStandardMaterial({
            color: 0x111111,
            roughness: 0.1,
            metalness: 0.8,
        });
        const glassMaterial = new THREE.MeshStandardMaterial({
            color: 0x88ccff,
            roughness: 0.0,
            metalness: 0.1,
            transparent: true,
            opacity: 0.5,
        });
        const tankMaterial = new THREE.MeshStandardMaterial({
            color: 0xdddd00,
            roughness: 0.3,
            metalness: 0.7,
        });
        const finMaterial = new THREE.MeshStandardMaterial({
            color: 0x1155aa,
            roughness: 0.5,
            metalness: 0.1,
        });

        // Torso
        const torsoGeo = new THREE.CapsuleGeometry(0.35, 0.7, 8, 16);
        const torso = new THREE.Mesh(torsoGeo, suitMaterial);
        torso.castShadow = true;
        this.diverGroup.add(torso);

        // Accent stripe on torso
        const stripeGeo = new THREE.CylinderGeometry(0.36, 0.36, 0.15, 16);
        const stripe = new THREE.Mesh(stripeGeo, suitAccent);
        stripe.position.y = 0.1;
        this.diverGroup.add(stripe);

        // Head
        const headGeo = new THREE.SphereGeometry(0.22, 16, 16);
        const head = new THREE.Mesh(headGeo, skinMaterial);
        head.position.y = 0.6;
        head.castShadow = true;
        this.diverGroup.add(head);

        // Diving hood
        const hoodGeo = new THREE.SphereGeometry(0.24, 16, 12, 0, Math.PI * 2, 0, Math.PI * 0.7);
        const hood = new THREE.Mesh(hoodGeo, suitMaterial);
        hood.position.y = 0.62;
        this.diverGroup.add(hood);

        // Mask
        const maskGeo = new THREE.BoxGeometry(0.28, 0.12, 0.15);
        const mask = new THREE.Mesh(maskGeo, maskMaterial);
        mask.position.set(0, 0.6, 0.15);
        this.diverGroup.add(mask);

        // Mask glass
        const glassGeo = new THREE.PlaneGeometry(0.24, 0.09);
        const glass = new THREE.Mesh(glassGeo, glassMaterial);
        glass.position.set(0, 0.6, 0.225);
        this.diverGroup.add(glass);

        // Regulator/mouthpiece
        const regGeo = new THREE.CylinderGeometry(0.03, 0.02, 0.12, 8);
        const reg = new THREE.Mesh(regGeo, new THREE.MeshStandardMaterial({ color: 0x333333, metalness: 0.5 }));
        reg.rotation.z = Math.PI / 2;
        reg.position.set(0.1, 0.5, 0.18);
        this.diverGroup.add(reg);

        // BCD (Buoyancy Control Device) vest
        const bcdLeft = new THREE.CapsuleGeometry(0.12, 0.4, 6, 8);
        const bcdMeshL = new THREE.Mesh(bcdLeft, suitAccent);
        bcdMeshL.position.set(0.32, 0.05, 0.05);
        bcdMeshL.castShadow = true;
        this.diverGroup.add(bcdMeshL);

        const bcdMeshR = new THREE.Mesh(bcdLeft.clone(), suitAccent);
        bcdMeshR.position.set(-0.32, 0.05, 0.05);
        bcdMeshR.castShadow = true;
        this.diverGroup.add(bcdMeshR);

        // Tank
        const tankGeo = new THREE.CapsuleGeometry(0.12, 0.65, 8, 16);
        const tank = new THREE.Mesh(tankGeo, tankMaterial);
        tank.position.set(0, 0.1, -0.28);
        tank.castShadow = true;
        this.diverGroup.add(tank);

        // Tank valve
        const valveGeo = new THREE.CylinderGeometry(0.06, 0.06, 0.06, 8);
        const valve = new THREE.Mesh(valveGeo, new THREE.MeshStandardMaterial({ color: 0x888888, metalness: 0.8 }));
        valve.position.set(0, 0.5, -0.28);
        this.diverGroup.add(valve);

        // Arms
        this.leftArm = new THREE.Group();
        this.rightArm = new THREE.Group();

        const upperArmGeo = new THREE.CapsuleGeometry(0.08, 0.3, 6, 8);
        const forearmGeo = new THREE.CapsuleGeometry(0.07, 0.25, 6, 8);

        // Left arm
        const leftUpper = new THREE.Mesh(upperArmGeo, suitMaterial);
        leftUpper.position.y = -0.15;
        leftUpper.castShadow = true;
        this.leftArm.add(leftUpper);

        const leftForearm = new THREE.Mesh(forearmGeo, suitMaterial);
        leftForearm.position.y = -0.43;
        leftForearm.castShadow = true;
        this.leftArm.add(leftForearm);

        // Left hand
        const handGeo = new THREE.SphereGeometry(0.06, 8, 8);
        const handL = new THREE.Mesh(handGeo, suitMaterial);
        handL.position.y = -0.62;
        this.leftArm.add(handL);

        // Left glove
        const gloveMat = new THREE.MeshStandardMaterial({ color: 0x222222 });
        handL.material = gloveMat;

        this.leftArm.position.set(0.4, 0.3, 0);
        this.diverGroup.add(this.leftArm);

        // Right arm
        const rightUpper = new THREE.Mesh(upperArmGeo.clone(), suitMaterial);
        rightUpper.position.y = -0.15;
        rightUpper.castShadow = true;
        this.rightArm.add(rightUpper);

        const rightForearm = new THREE.Mesh(forearmGeo.clone(), suitMaterial);
        rightForearm.position.y = -0.43;
        rightForearm.castShadow = true;
        this.rightArm.add(rightForearm);

        const handR = new THREE.Mesh(handGeo.clone(), gloveMat);
        handR.position.y = -0.62;
        this.rightArm.add(handR);

        this.rightArm.position.set(-0.4, 0.3, 0);
        this.diverGroup.add(this.rightArm);

        // Legs
        this.leftLeg = new THREE.Group();
        this.rightLeg = new THREE.Group();

        const upperLegGeo = new THREE.CapsuleGeometry(0.1, 0.35, 6, 8);
        const lowerLegGeo = new THREE.CapsuleGeometry(0.08, 0.3, 6, 8);

        // Left leg
        const leftThigh = new THREE.Mesh(upperLegGeo, suitMaterial);
        leftThigh.position.y = -0.18;
        leftThigh.castShadow = true;
        this.leftLeg.add(leftThigh);

        const leftCalf = new THREE.Mesh(lowerLegGeo, suitMaterial);
        leftCalf.position.y = -0.50;
        leftCalf.castShadow = true;
        this.leftLeg.add(leftCalf);

        // Left fin
        this.leftFin = new THREE.Group();
        const finShape = new THREE.Shape();
        finShape.moveTo(0, 0);
        finShape.lineTo(-0.08, -0.5);
        finShape.quadraticCurveTo(0, -0.6, 0.08, -0.5);
        finShape.lineTo(0, 0);

        const finExtrudeSettings = { steps: 1, depth: 0.02, bevelEnabled: false };
        const finGeo = new THREE.ExtrudeGeometry(finShape, finExtrudeSettings);
        const finMesh = new THREE.Mesh(finGeo, finMaterial);
        finMesh.position.set(0, 0, -0.01);
        this.leftFin.add(finMesh);
        this.leftFin.position.y = -0.72;
        this.leftLeg.add(this.leftFin);

        this.leftLeg.position.set(0.18, -0.55, 0);
        this.diverGroup.add(this.leftLeg);

        // Right leg
        const rightThigh = new THREE.Mesh(upperLegGeo.clone(), suitMaterial);
        rightThigh.position.y = -0.18;
        rightThigh.castShadow = true;
        this.rightLeg.add(rightThigh);

        const rightCalf = new THREE.Mesh(lowerLegGeo.clone(), suitMaterial);
        rightCalf.position.y = -0.50;
        rightCalf.castShadow = true;
        this.rightLeg.add(rightCalf);

        // Right fin
        this.rightFin = new THREE.Group();
        const finMesh2 = new THREE.Mesh(finGeo.clone(), finMaterial);
        finMesh2.position.set(0, 0, -0.01);
        this.rightFin.add(finMesh2);
        this.rightFin.position.y = -0.72;
        this.rightLeg.add(this.rightFin);

        this.rightLeg.position.set(-0.18, -0.55, 0);
        this.diverGroup.add(this.rightLeg);

        // Position the diver horizontally (swimming position)
        this.diverGroup.rotation.x = Math.PI / 2 * 0.85;

        // Wrapper for path following
        this.diverWrapper = new THREE.Group();
        this.diverWrapper.add(this.diverGroup);
        this.diverWrapper.position.copy(CONFIG.diver.startPos);
        this.scene.add(this.diverWrapper);
    }

    generateDiverPath() {
        // Create a smooth looping path for the diver
        const points = [
            new THREE.Vector3(0, -8, 0),
            new THREE.Vector3(15, -12, 10),
            new THREE.Vector3(25, -18, 5),
            new THREE.Vector3(30, -25, -10),
            new THREE.Vector3(20, -35, -25),
            new THREE.Vector3(5, -40, -30),
            new THREE.Vector3(-10, -38, -20),
            new THREE.Vector3(-20, -30, -5),
            new THREE.Vector3(-25, -22, 10),
            new THREE.Vector3(-18, -15, 20),
            new THREE.Vector3(-5, -10, 18),
            new THREE.Vector3(8, -8, 10),
            new THREE.Vector3(0, -8, 0),
        ];

        this.diverCurve = new THREE.CatmullRomCurve3(points, true, 'catmullrom', 0.5);
        this.diverPathLength = this.diverCurve.getLength();
        this.diverProgress = 0;
    }

    createUnderwaterEnvironment() {
        this.createRocks();
        this.createCoral();
        this.createSeaweed();
        this.createGodRays();
    }

    createRocks() {
        const rockMaterial = new THREE.MeshStandardMaterial({
            color: 0x4a5a4a,
            roughness: 0.9,
            metalness: 0.1,
            flatShading: true,
        });

        for (let i = 0; i < 40; i++) {
            const size = 0.5 + Math.random() * 4;
            const geo = new THREE.DodecahedronGeometry(size, 1);

            // Deform for natural look
            const pos = geo.attributes.position;
            for (let j = 0; j < pos.count; j++) {
                pos.setX(j, pos.getX(j) + (Math.random() - 0.5) * size * 0.4);
                pos.setY(j, pos.getY(j) + (Math.random() - 0.5) * size * 0.3);
                pos.setZ(j, pos.getZ(j) + (Math.random() - 0.5) * size * 0.4);
            }
            geo.computeVertexNormals();

            const mat = rockMaterial.clone();
            mat.color = new THREE.Color().setHSL(
                0.25 + Math.random() * 0.15,
                0.1 + Math.random() * 0.15,
                0.2 + Math.random() * 0.15
            );

            const rock = new THREE.Mesh(geo, mat);
            const dist = 10 + Math.random() * 80;
            const angle = Math.random() * Math.PI * 2;
            rock.position.set(
                Math.cos(angle) * dist,
                CONFIG.water.depth + size * 0.3 + Math.random() * 5,
                Math.sin(angle) * dist
            );
            rock.rotation.set(
                Math.random() * Math.PI,
                Math.random() * Math.PI,
                Math.random() * Math.PI
            );
            rock.castShadow = true;
            rock.receiveShadow = true;
            this.scene.add(rock);
        }
    }

    createCoral() {
        const coralColors = [0xcc3355, 0xff6644, 0xee8855, 0xcc66aa, 0xff4477, 0xdd7733, 0xaa44cc];

        for (let i = 0; i < 60; i++) {
            const type = Math.floor(Math.random() * 3);
            let coral;

            if (type === 0) {
                // Branch coral
                coral = this.createBranchCoral(coralColors[Math.floor(Math.random() * coralColors.length)]);
            } else if (type === 1) {
                // Fan coral
                coral = this.createFanCoral(coralColors[Math.floor(Math.random() * coralColors.length)]);
            } else {
                // Tube coral
                coral = this.createTubeCoral(coralColors[Math.floor(Math.random() * coralColors.length)]);
            }

            const dist = 5 + Math.random() * 70;
            const angle = Math.random() * Math.PI * 2;
            coral.position.set(
                Math.cos(angle) * dist,
                CONFIG.water.depth + Math.random() * 8,
                Math.sin(angle) * dist
            );
            coral.rotation.y = Math.random() * Math.PI * 2;
            this.scene.add(coral);
        }
    }

    createBranchCoral(color) {
        const group = new THREE.Group();
        const mat = new THREE.MeshStandardMaterial({
            color: color,
            roughness: 0.7,
            metalness: 0.0,
        });

        const branchCount = 3 + Math.floor(Math.random() * 5);
        for (let i = 0; i < branchCount; i++) {
            const height = 0.5 + Math.random() * 2;
            const radius = 0.05 + Math.random() * 0.08;
            const geo = new THREE.CylinderGeometry(radius * 0.3, radius, height, 6);
            const branch = new THREE.Mesh(geo, mat);

            branch.position.set(
                (Math.random() - 0.5) * 0.5,
                height / 2,
                (Math.random() - 0.5) * 0.5
            );
            branch.rotation.set(
                (Math.random() - 0.5) * 0.5,
                Math.random() * Math.PI * 2,
                (Math.random() - 0.5) * 0.5
            );
            branch.castShadow = true;
            group.add(branch);

            // Sub-branches
            if (Math.random() > 0.4) {
                const subH = height * 0.5;
                const subGeo = new THREE.CylinderGeometry(radius * 0.15, radius * 0.4, subH, 5);
                const sub = new THREE.Mesh(subGeo, mat);
                sub.position.set(
                    branch.position.x + (Math.random() - 0.5) * 0.3,
                    height * 0.7,
                    branch.position.z + (Math.random() - 0.5) * 0.3
                );
                sub.rotation.z = (Math.random() - 0.5) * 0.8;
                group.add(sub);
            }
        }

        return group;
    }

    createFanCoral(color) {
        const group = new THREE.Group();
        const mat = new THREE.MeshStandardMaterial({
            color: color,
            roughness: 0.6,
            metalness: 0.0,
            side: THREE.DoubleSide,
        });

        // Create fan shape
        const shape = new THREE.Shape();
        shape.moveTo(0, 0);
        shape.quadraticCurveTo(-0.8, 1.5, -0.5, 2.5);
        shape.quadraticCurveTo(0, 3.0, 0.5, 2.5);
        shape.quadraticCurveTo(0.8, 1.5, 0, 0);

        const geo = new THREE.ShapeGeometry(shape, 8);
        const scale = 0.3 + Math.random() * 0.7;
        const fan = new THREE.Mesh(geo, mat);
        fan.scale.setScalar(scale);
        fan.castShadow = true;
        group.add(fan);

        // Stem
        const stemGeo = new THREE.CylinderGeometry(0.03 * scale, 0.05 * scale, 0.3 * scale, 6);
        const stem = new THREE.Mesh(stemGeo, mat);
        stem.position.y = -0.15 * scale;
        group.add(stem);

        return group;
    }

    createTubeCoral(color) {
        const group = new THREE.Group();
        const mat = new THREE.MeshStandardMaterial({
            color: color,
            roughness: 0.7,
            metalness: 0.0,
        });

        const count = 3 + Math.floor(Math.random() * 6);
        for (let i = 0; i < count; i++) {
            const h = 0.3 + Math.random() * 1.2;
            const r = 0.04 + Math.random() * 0.06;
            const geo = new THREE.CylinderGeometry(r, r * 1.2, h, 8, 1, true);
            const tube = new THREE.Mesh(geo, mat);
            tube.position.set(
                (Math.random() - 0.5) * 0.3,
                h / 2,
                (Math.random() - 0.5) * 0.3
            );
            tube.castShadow = true;
            group.add(tube);

            // Tube rim
            const rimGeo = new THREE.TorusGeometry(r, r * 0.3, 6, 8);
            const rim = new THREE.Mesh(rimGeo, mat);
            rim.position.copy(tube.position);
            rim.position.y += h / 2;
            rim.rotation.x = Math.PI / 2;
            group.add(rim);
        }

        return group;
    }

    createSeaweed() {
        this.seaweedList = [];

        for (let i = 0; i < 80; i++) {
            const group = new THREE.Group();
            const strandCount = 2 + Math.floor(Math.random() * 4);
            const baseHeight = 2 + Math.random() * 6;

            const color = new THREE.Color().setHSL(
                0.25 + Math.random() * 0.12,
                0.5 + Math.random() * 0.3,
                0.15 + Math.random() * 0.2
            );

            const mat = new THREE.MeshStandardMaterial({
                color: color,
                roughness: 0.8,
                metalness: 0.0,
                side: THREE.DoubleSide,
            });

            for (let s = 0; s < strandCount; s++) {
                const height = baseHeight * (0.7 + Math.random() * 0.6);
                const segments = 8;
                const width = 0.08 + Math.random() * 0.15;

                const geometry = new THREE.PlaneGeometry(width, height, 1, segments);
                geometry.translate(0, height / 2, 0);

                const mesh = new THREE.Mesh(geometry, mat);
                mesh.position.set(
                    (Math.random() - 0.5) * 0.3,
                    0,
                    (Math.random() - 0.5) * 0.3
                );
                mesh.rotation.y = Math.random() * Math.PI * 2;
                group.add(mesh);

                this.seaweedList.push({
                    mesh: mesh,
                    geometry: geometry,
                    originalPositions: geometry.attributes.position.array.slice(),
                    speed: 0.5 + Math.random() * 1.0,
                    phase: Math.random() * Math.PI * 2,
                    amplitude: 0.15 + Math.random() * 0.25,
                });
            }

            const dist = 3 + Math.random() * 80;
            const angle = Math.random() * Math.PI * 2;
            group.position.set(
                Math.cos(angle) * dist,
                CONFIG.water.depth + Math.random() * 5,
                Math.sin(angle) * dist
            );
            this.scene.add(group);
        }
    }

    createGodRays() {
        const geometry = new THREE.PlaneGeometry(CONFIG.caustics.size, 80, 1, 1);
        const material = new THREE.ShaderMaterial({
            vertexShader: godRaysVertexShader,
            fragmentShader: godRaysFragmentShader,
            uniforms: {
                uTime: { value: 0 },
                uIntensity: { value: 0.5 },
            },
            transparent: true,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
            side: THREE.DoubleSide,
        });

        // Multiple ray planes at different angles
        for (let i = 0; i < 4; i++) {
            const rays = new THREE.Mesh(geometry.clone(), material.clone());
            rays.position.set(
                (Math.random() - 0.5) * 40,
                -20,
                (Math.random() - 0.5) * 40
            );
            rays.rotation.y = (Math.PI / 4) * i;
            rays.renderOrder = 5;
            this.scene.add(rays);
        }

        this.godRayMaterial = material;
    }

    createCaustics() {
        const geometry = new THREE.PlaneGeometry(CONFIG.caustics.size, CONFIG.caustics.size);
        geometry.rotateX(-Math.PI / 2);

        this.causticsMaterial = new THREE.ShaderMaterial({
            vertexShader: causticsVertexShader,
            fragmentShader: causticsFragmentShader,
            uniforms: {
                uTime: { value: 0 },
                uIntensity: { value: 0.8 },
            },
            transparent: true,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
        });

        const caustics = new THREE.Mesh(geometry, this.causticsMaterial);
        caustics.position.y = CONFIG.water.depth + 0.5;
        caustics.renderOrder = 2;
        this.scene.add(caustics);

        // Second caustics layer higher up
        const caustics2 = new THREE.Mesh(geometry.clone(), this.causticsMaterial.clone());
        caustics2.position.y = CONFIG.water.depth + 15;
        caustics2.material.uniforms.uIntensity.value = 0.4;
        caustics2.renderOrder = 2;
        this.scene.add(caustics2);
        this.causticsMaterial2 = caustics2.material;
    }

    createParticles() {
        // Floating particles (plankton, debris)
        const count = 2000;
        const geometry = new THREE.BufferGeometry();
        const positions = new Float32Array(count * 3);
        const sizes = new Float32Array(count);
        const alphas = new Float32Array(count);

        for (let i = 0; i < count; i++) {
            positions[i * 3] = (Math.random() - 0.5) * 150;
            positions[i * 3 + 1] = Math.random() * -70 - 2;
            positions[i * 3 + 2] = (Math.random() - 0.5) * 150;
            sizes[i] = Math.random() * 3 + 1;
            alphas[i] = Math.random() * 0.5 + 0.2;
        }

        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geometry.setAttribute('size', new THREE.BufferAttribute(sizes, 1));
        geometry.setAttribute('alpha', new THREE.BufferAttribute(alphas, 1));

        const material = new THREE.ShaderMaterial({
            vertexShader: `
                attribute float size;
                attribute float alpha;
                varying float vAlpha;
                void main() {
                    vAlpha = alpha;
                    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
                    gl_PointSize = size * (150.0 / -mvPosition.z);
                    gl_Position = projectionMatrix * mvPosition;
                }
            `,
            fragmentShader: `
                varying float vAlpha;
                void main() {
                    float dist = length(gl_PointCoord - vec2(0.5));
                    if(dist > 0.5) discard;
                    float alpha = smoothstep(0.5, 0.1, dist) * vAlpha;
                    gl_FragColor = vec4(0.7, 0.85, 0.9, alpha);
                }
            `,
            transparent: true,
            depthWrite: false,
            blending: THREE.AdditiveBlending,
        });

        this.particles = new THREE.Points(geometry, material);
        this.scene.add(this.particles);
        this.particlePositions = positions;
    }

    createBubbles() {
        // Diver bubbles system
        const count = 100;
        const geometry = new THREE.BufferGeometry();
        const positions = new Float32Array(count * 3);
        const sizes = new Float32Array(count);
        const velocities = new Float32Array(count * 3);
        const lifetimes = new Float32Array(count);

        for (let i = 0; i < count; i++) {
            positions[i * 3] = 0;
            positions[i * 3 + 1] = -1000; // Start offscreen
            positions[i * 3 + 2] = 0;
            sizes[i] = 0;
            velocities[i * 3] = 0;
            velocities[i * 3 + 1] = 0;
            velocities[i * 3 + 2] = 0;
            lifetimes[i] = 0;
        }

        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geometry.setAttribute('size', new THREE.BufferAttribute(sizes, 1));

        const material = new THREE.ShaderMaterial({
            vertexShader: `
                attribute float size;
                varying float vSize;
                void main() {
                    vSize = size;
                    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
                    gl_PointSize = size * (200.0 / -mvPosition.z);
                    gl_Position = projectionMatrix * mvPosition;
                }
            `,
            fragmentShader: `
                varying float vSize;
                void main() {
                    float dist = length(gl_PointCoord - vec2(0.5));
                    if(dist > 0.5) discard;
                    float rim = smoothstep(0.3, 0.5, dist);
                    float center = smoothstep(0.5, 0.0, dist) * 0.3;
                    float alpha = (rim * 0.6 + center) * min(vSize / 3.0, 1.0);
                    vec3 color = mix(vec3(0.6, 0.8, 1.0), vec3(0.9, 0.95, 1.0), rim);
                    gl_FragColor = vec4(color, alpha);
                }
            `,
            transparent: true,
            depthWrite: false,
            blending: THREE.AdditiveBlending,
        });

        this.bubbleSystem = new THREE.Points(geometry, material);
        this.scene.add(this.bubbleSystem);
        this.bubbleData = {
            positions,
            sizes,
            velocities,
            lifetimes,
            count,
            nextBubble: 0,
            timer: 0,
        };
    }

    emitBubble(position) {
        const bd = this.bubbleData;
        const i = bd.nextBubble;

        bd.positions[i * 3] = position.x + (Math.random() - 0.5) * 0.3;
        bd.positions[i * 3 + 1] = position.y + 0.5;
        bd.positions[i * 3 + 2] = position.z + (Math.random() - 0.5) * 0.3;

        bd.sizes[i] = 1 + Math.random() * 4;
        bd.velocities[i * 3] = (Math.random() - 0.5) * 0.3;
        bd.velocities[i * 3 + 1] = 0.8 + Math.random() * 1.5;
        bd.velocities[i * 3 + 2] = (Math.random() - 0.5) * 0.3;
        bd.lifetimes[i] = 3 + Math.random() * 5;

        bd.nextBubble = (bd.nextBubble + 1) % bd.count;
    }

    setupPostProcessing() {
        this.composer = new EffectComposer(this.renderer);

        const renderPass = new RenderPass(this.scene, this.camera);
        this.composer.addPass(renderPass);

        // Bloom for light effects
        const bloomPass = new UnrealBloomPass(
            new THREE.Vector2(window.innerWidth, window.innerHeight),
            0.4,  // strength
            0.8,  // radius
            0.7   // threshold
        );
        this.composer.addPass(bloomPass);

        // Underwater distortion
        this.underwaterPass = new ShaderPass(underwaterShader);
        this.composer.addPass(this.underwaterPass);
    }

    setupEventListeners() {
        window.addEventListener('resize', () => {
            this.camera.aspect = window.innerWidth / window.innerHeight;
            this.camera.updateProjectionMatrix();
            this.renderer.setSize(window.innerWidth, window.innerHeight);
            this.composer.setSize(window.innerWidth, window.innerHeight);
        });
    }

    animateDiver(dt) {
        // Move along path
        const speed = CONFIG.diver.swimSpeed;
        this.diverProgress += (speed * dt) / this.diverPathLength;
        if (this.diverProgress > 1) this.diverProgress -= 1;

        const currentPos = this.diverCurve.getPointAt(this.diverProgress);
        const lookAhead = this.diverCurve.getPointAt((this.diverProgress + 0.01) % 1);

        // Smooth position
        this.diverWrapper.position.lerp(currentPos, dt * 3);

        // Smooth rotation to face direction
        const direction = new THREE.Vector3().subVectors(lookAhead, currentPos).normalize();
        const targetQuat = new THREE.Quaternion();
        const rotMatrix = new THREE.Matrix4();
        rotMatrix.lookAt(new THREE.Vector3(), direction, new THREE.Vector3(0, 1, 0));
        targetQuat.setFromRotationMatrix(rotMatrix);
        this.diverWrapper.quaternion.slerp(targetQuat, dt * 2);

        // Swimming animation
        const swimCycle = this.time * 2.5;

        // Legs - flutter kick
        const kickAngle = Math.sin(swimCycle) * 0.4;
        this.leftLeg.rotation.x = kickAngle;
        this.rightLeg.rotation.x = -kickAngle;

        // Fins flex
        const finFlex = Math.sin(swimCycle + 0.5) * 0.3;
        this.leftFin.rotation.x = finFlex;
        this.rightFin.rotation.x = -finFlex;

        // Arms - gentle movement
        const armSwing = Math.sin(swimCycle * 0.5) * 0.2;
        this.leftArm.rotation.x = -0.3 + armSwing;
        this.rightArm.rotation.x = -0.3 - armSwing;
        this.leftArm.rotation.z = -0.15 + Math.sin(swimCycle * 0.7) * 0.1;
        this.rightArm.rotation.z = 0.15 - Math.sin(swimCycle * 0.7) * 0.1;

        // Subtle body roll
        this.diverGroup.rotation.z = Math.sin(swimCycle * 0.5) * 0.05;
        this.diverGroup.rotation.y = Math.sin(swimCycle * 0.3) * 0.03;

        // Update diver light
        this.diverLight.position.copy(this.diverWrapper.position);
        this.diverLight.position.y += 1;
    }

    updateBubbles(dt) {
        const bd = this.bubbleData;

        // Emit new bubbles
        bd.timer += dt;
        if (bd.timer > 0.08) {
            bd.timer = 0;
            if (Math.random() > 0.3) {
                this.emitBubble(this.diverWrapper.position);
            }
        }

        // Update existing bubbles
        for (let i = 0; i < bd.count; i++) {
            if (bd.lifetimes[i] > 0) {
                bd.lifetimes[i] -= dt;

                bd.positions[i * 3] += bd.velocities[i * 3] * dt;
                bd.positions[i * 3 + 1] += bd.velocities[i * 3 + 1] * dt;
                bd.positions[i * 3 + 2] += bd.velocities[i * 3 + 2] * dt;

                // Wobble
                bd.positions[i * 3] += Math.sin(this.time * 3 + i) * 0.01;
                bd.positions[i * 3 + 2] += Math.cos(this.time * 2.5 + i * 1.3) * 0.01;

                // Accelerate upward slightly
                bd.velocities[i * 3 + 1] += dt * 0.3;

                // Grow slightly
                bd.sizes[i] += dt * 0.3;

                // Kill if above water
                if (bd.positions[i * 3 + 1] > 1) {
                    bd.lifetimes[i] = 0;
                    bd.positions[i * 3 + 1] = -1000;
                    bd.sizes[i] = 0;
                }

                if (bd.lifetimes[i] <= 0) {
                    bd.positions[i * 3 + 1] = -1000;
                    bd.sizes[i] = 0;
                }
            }
        }

        this.bubbleSystem.geometry.attributes.position.needsUpdate = true;
        this.bubbleSystem.geometry.attributes.size.needsUpdate = true;
    }

    updateSeaweed(dt) {
        for (const sw of this.seaweedList) {
            const positions = sw.geometry.attributes.position.array;
            const original = sw.originalPositions;
            const vertCount = positions.length / 3;
            const segmentsPerStrand = vertCount / 2; // PlaneGeometry has 2 verts per row

            for (let i = 0; i < vertCount; i++) {
                const row = Math.floor(i / 2);
                const heightFactor = row / (segmentsPerStrand - 1);

                const sway = Math.sin(this.time * sw.speed + sw.phase + heightFactor * 2) * sw.amplitude * heightFactor;
                const sway2 = Math.cos(this.time * sw.speed * 0.7 + sw.phase + heightFactor * 1.5) * sw.amplitude * 0.5 * heightFactor;

                positions[i * 3] = original[i * 3] + sway;
                positions[i * 3 + 2] = original[i * 3 + 2] + sway2;
            }

            sw.geometry.attributes.position.needsUpdate = true;
        }
    }

    updateParticles(dt) {
        const positions = this.particlePositions;
        const count = positions.length / 3;

        for (let i = 0; i < count; i++) {
            // Gentle drift
            positions[i * 3] += Math.sin(this.time * 0.2 + i) * 0.01;
            positions[i * 3 + 1] += (Math.sin(this.time * 0.3 + i * 0.5) * 0.005 + 0.003);
            positions[i * 3 + 2] += Math.cos(this.time * 0.15 + i * 0.7) * 0.01;

            // Reset if too high
            if (positions[i * 3 + 1] > -1) {
                positions[i * 3 + 1] = -70;
            }
        }

        this.particles.geometry.attributes.position.needsUpdate = true;
    }

    updateCamera(dt) {
        const diverPos = this.diverWrapper.position;
        const lookAhead = this.diverCurve.getPointAt((this.diverProgress + 0.05) % 1);

        // Camera orbits gently while following diver
        const orbitAngle = this.time * 0.08;
        const orbitRadius = CONFIG.camera.distance + Math.sin(this.time * 0.15) * 3;

        const targetCamPos = new THREE.Vector3(
            diverPos.x + Math.cos(orbitAngle) * orbitRadius,
            diverPos.y + CONFIG.camera.height + Math.sin(this.time * 0.1) * 2,
            diverPos.z + Math.sin(orbitAngle) * orbitRadius
        );

        this.camera.position.lerp(targetCamPos, dt * 1.2);

        // Smooth look target
        const lookTarget = new THREE.Vector3().lerpVectors(diverPos, lookAhead, 0.5);
        lookTarget.y += Math.sin(this.time * 0.2) * 0.5;

        const currentLookAt = new THREE.Vector3();
        this.camera.getWorldDirection(currentLookAt);
        currentLookAt.multiplyScalar(10).add(this.camera.position);
        currentLookAt.lerp(lookTarget, dt * 2);

        this.camera.lookAt(lookTarget);
    }

    updateHUD() {
        const depth = Math.max(0, -this.diverWrapper.position.y);
        document.getElementById('depth-value').textContent = depth.toFixed(1);
    }

    updateUniforms() {
        // Water
        this.waterMaterial.uniforms.uTime.value = this.time;
        this.waterMaterial.uniforms.uCameraPosition.value.copy(this.camera.position);

        // Caustics
        this.causticsMaterial.uniforms.uTime.value = this.time;
        if (this.causticsMaterial2) {
            this.causticsMaterial2.uniforms.uTime.value = this.time;
        }

        // God rays
        if (this.godRayMaterial) {
            this.godRayMaterial.uniforms.uTime.value = this.time;
        }

        // Underwater post-processing
        const underwaterAmount = this.camera.position.y < 0 ? 1.0 : 0.0;
        this.underwaterPass.uniforms.uTime.value = this.time;
        this.underwaterPass.uniforms.uUnderwaterAmount.value = underwaterAmount;

        // Dynamic fog based on depth
        const depth = -this.camera.position.y;
        const fogDensity = 0.008 + Math.max(0, depth) * 0.0003;
        this.scene.fog.density = fogDensity;

        // Darken scene with depth
        const depthFactor = Math.max(0, Math.min(1, depth / 60));
        const bgColor = new THREE.Color(CONFIG.fog.color).lerp(new THREE.Color(0x020e1a), depthFactor * 0.7);
        this.scene.background = bgColor;
        this.scene.fog.color = bgColor;

        // Adjust exposure with depth
        this.renderer.toneMappingExposure = 1.0 - depthFactor * 0.5;
    }

    animate() {
        requestAnimationFrame(() => this.animate());

        const dt = Math.min(this.clock.getDelta(), 0.05);
        this.time += dt;

        this.animateDiver(dt);
        this.updateBubbles(dt);
        this.updateSeaweed(dt);
        this.updateParticles(dt);
        this.updateCamera(dt);
        this.updateUniforms();
        this.updateHUD();

        this.composer.render();
    }
}

// Start the game
new DeepBlueGame();
