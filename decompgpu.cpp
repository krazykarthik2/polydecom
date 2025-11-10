// main.cpp
// Compile with: g++ -std=c++17 -O2 -I/path/to/eigen main.cpp -o simplify `pkg-config --cflags --libs raylib`

#include <raylib.h>
#include <Eigen/Dense>
#include "raymath.h" // <--- Needed for MatrixTranslate, MatrixScale, MatrixMultiply

#include <vector>
#include <array>
#include <unordered_map>
#include <unordered_set>
#include <queue>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <limits>
#include <cmath>
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <thread>
#include <atomic>
#include <mutex>
#include <memory>
#include <cstring>

#ifdef USE_SYCL
#if __has_include(<CL/sycl.hpp>)
#include <CL/sycl.hpp>
using namespace cl::sycl;
#elif __has_include(<sycl/sycl.hpp>)
#include <sycl/sycl.hpp>
using namespace sycl;
#endif
#endif

using Eigen::Matrix4d;
using Eigen::Vector3d;
using Eigen::Vector4d;
namespace fs = std::filesystem;

// Simple Phong light structure
struct Light
{
    Vector3 position;
    Vector3 startPosition;    // position at start of move
    Vector3 targetPosition;   // desired position to move towards
    double moveStartTime;     // GetTime() when move started
    float moveDuration;       // seconds (e.g. 0.3f)
    bool moving;              // whether a smooth move is in progress
    Color color;
    float intensity;
    bool active;
};

// Ease-in-out cubic: smooth start and end
static inline float easeInOutCubic(float t)
{
    if (t < 0.5f)
        return 4.0f * t * t * t;
    float f = -2.0f * t + 2.0f;
    return 1.0f - (f * f * f) / 2.0f;
}

// Animated "flame" color helper
Color FlameColor(float t)
{
    float flicker = 0.8f + 0.2f * sinf(t * 10.0f + sinf(t * 2.0f));
    unsigned char r = (unsigned char)(255 * flicker);
    unsigned char g = (unsigned char)(120 * flicker);
    unsigned char b = (unsigned char)(40 * flicker);
    return (Color){r, g, b, 255};
}

// ---------- Simple OBJ loader (triangles only) ----------
struct MeshData
{
    std::vector<Vector3d> verts;
    std::vector<std::array<int, 3>> faces; // indices into verts (0-based)
};

bool LoadOBJ(const std::string &path, MeshData &out)
{
    std::cerr << "[enter] LoadOBJ: " << path << "\n";
    std::ifstream ifs(path);
    if (!ifs.is_open())
    {
        std::cerr << "Failed to open OBJ: " << path << "\n";
        return false;
    }
    std::string line;
    while (std::getline(ifs, line))
    {
        if (line.size() == 0)
            continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "v")
        {
            double x, y, z;
            iss >> x >> y >> z;
            out.verts.emplace_back(x, y, z);
        }
        else if (tag == "f")
        {
            // accept only tri faces (a/b/c or a//c formats)
            std::string a, b, c;
            iss >> a >> b >> c;
            auto parseIndex = [](const std::string &s) -> int
            {
                // parse "idx" or "idx/.." -> return idx-1
                size_t p = s.find('/');
                std::string t = (p == std::string::npos ? s : s.substr(0, p));
                return std::stoi(t) - 1;
            };
            int ia = parseIndex(a), ib = parseIndex(b), ic = parseIndex(c);
            out.faces.push_back({ia, ib, ic});
        }
    }
    return true;
}

// ---------- QEM simplifier (naive but functional) ----------
struct EdgeKey
{
    int a, b;
    EdgeKey(int i, int j)
    {
        if (i < j)
        {
            a = i;
            b = j;
        }
        else
        {
            a = j;
            b = i;
        }
    }
    bool operator==(EdgeKey const &o) const { return a == o.a && b == o.b; }
};
struct EdgeKeyHash
{
    std::size_t operator()(EdgeKey const &e) const noexcept
    {
        return (std::size_t(e.a) << 32) ^ std::size_t(e.b);
    }
};

struct SimplMesh
{
    std::vector<Vector3d> V;
    std::vector<std::array<int, 3>> F;
};

// Globals to support background simplification + progress reporting
static std::atomic<bool> g_simpl_running(false);
static std::atomic<int> g_simpl_currentTriangles(0);
static int g_simpl_targetTriangles = 0;
static std::mutex g_simpl_mutex;
static std::unique_ptr<SimplMesh> g_simpl_result;
static std::atomic<bool> g_simpl_done(false);

static Matrix4d planeQuadric(const Vector3d &a, const Vector3d &b, const Vector3d &c)
{
    // std::cerr << "[enter] planeQuadric\n";
    Vector3d n = (b - a).cross(c - a);
    double nlen = n.norm();
    if (nlen < 1e-12)
        return Matrix4d::Zero();
    n /= nlen;
    double d = -n.dot(a);
    Vector4d p;
    p << n(0), n(1), n(2), d;
    return p * p.transpose();
}

// Compute per-vertex quadrics by computing per-face quadrics (optionally on GPU) then summing per-vertex.
static void computePlaneQuadrics(const std::vector<Vector3d> &V,
                                 const std::vector<std::array<int,3>> &F,
                                 std::vector<Matrix4d> &Qout)
{
#ifdef USE_SYCL
    // GPU path: compute per-face quadrics in parallel, then sum on host.
    try {
        queue q{ default_selector_v };
        int nF = (int)F.size();
        int nV = (int)V.size();
        // allocate USM arrays
        auto Vd = malloc_shared<Vector3d>(nV, q);
        auto Fd = malloc_shared<std::array<int,3>>(nF, q);
        auto Qf = malloc_shared<Matrix4d>(nF, q);
        memcpy(Vd, V.data(), sizeof(Vector3d)*nV);
        memcpy(Fd, F.data(), sizeof(std::array<int,3>)*nF);
        // kernel
        q.parallel_for(range<1>(nF), [=](id<1> i){
            auto f = Fd[i];
            Vector3d a = Vd[f[0]], b = Vd[f[1]], c = Vd[f[2]];
            Vector3d n = (b - a).cross(c - a);
            double nlen = n.norm();
            Matrix4d K = Matrix4d::Zero();
            if (nlen > 1e-12) {
                n /= nlen;
                double d = -n.dot(a);
                Vector4d p; p << n(0), n(1), n(2), d;
                K = p * p.transpose();
            }
            Qf[i] = K;
        }).wait();
        // sum into per-vertex Q
        Qout.assign((size_t)nV, Matrix4d::Zero());
        for (int fi = 0; fi < nF; ++fi) {
            auto f = F[fi];
            for (int j=0;j<3;++j) Qout[f[j]] += Qf[fi];
        }
        free(Vd, q); free(Fd, q); free(Qf, q);
        return;
    }
    catch (...) { /* fall back to CPU below */ }
#endif
    // CPU fallback
    int nV = (int)V.size();
    int nF = (int)F.size();
    Qout.assign((size_t)nV, Matrix4d::Zero());
    for (int fi = 0; fi < nF; ++fi)
    {
        auto f = F[fi];
        Vector3d a = V[f[0]], b = V[f[1]], c = V[f[2]];
        Matrix4d K = planeQuadric(a,b,c);
        for (int j=0;j<3;++j) Qout[f[j]] += K;
    }
}

// Compute per-vertex normals by accumulating face normals (optionally on GPU)
static void computeVertexNormals(const std::vector<Vector3d> &V,
                                 const std::vector<std::array<int,3>> &F,
                                 std::vector<Vector3d> &normals)
{
#ifdef USE_SYCL
    try {
        queue q{ default_selector_v };
        int nF = (int)F.size();
        int nV = (int)V.size();
        auto Vd = malloc_shared<Vector3d>(nV, q);
        auto Fd = malloc_shared<std::array<int,3>>(nF, q);
        auto Nd = malloc_shared<Vector3d>(nV, q);
        memcpy(Vd, V.data(), sizeof(Vector3d)*nV);
        memcpy(Fd, F.data(), sizeof(std::array<int,3>)*nF);
        // initialize Nd
        for (int i=0;i<nV;++i) Nd[i] = Vector3d::Zero();
        q.parallel_for(range<1>(nF), [=](id<1> i){
            auto f = Fd[i];
            Vector3d A = Vd[f[0]], B = Vd[f[1]], C = Vd[f[2]];
            Vector3d n = (B - A).cross(C - A);
            // atomic add per component
            for (int j=0;j<3;++j) {
                // atomic_ref over doubles not portable in older SYCL - wrap in try/catch
                atomic_ref<double, memory_order::relaxed, memory_scope::device, access::address_space::global_space> ax(Nd[f[j]].x());
                atomic_ref<double, memory_order::relaxed, memory_scope::device, access::address_space::global_space> ay(Nd[f[j]].y());
                atomic_ref<double, memory_order::relaxed, memory_scope::device, access::address_space::global_space> az(Nd[f[j]].z());
                ax.fetch_add(n(0)); ay.fetch_add(n(1)); az.fetch_add(n(2));
            }
        }).wait();
        normals.assign((size_t)nV, Vector3d::Zero());
        for (int i=0;i<nV;++i) normals[i] = Nd[i];
        free(Vd, q); free(Fd, q); free(Nd, q);
        return;
    }
    catch (...) { /* fall back to CPU below */ }
#endif
    // CPU fallback
    int nV = (int)V.size();
    int nF = (int)F.size();
    normals.assign((size_t)nV, Vector3d::Zero());
    for (int i=0;i<nF;++i)
    {
        auto f = F[i];
        Vector3d A = V[f[0]], B = V[f[1]], C = V[f[2]];
        Vector3d n = (B - A).cross(C - A);
        normals[f[0]] += n; normals[f[1]] += n; normals[f[2]] += n;
    }
}

SimplMesh simplifyQEM(const MeshData &src, int targetTriangles)
{
    std::cerr << "[enter] simplifyQEM: targetTriangles=" << targetTriangles << "\n";
    // initialize progress reporting if a background worker is watching
    g_simpl_currentTriangles.store((int)src.faces.size());
    g_simpl_targetTriangles = targetTriangles;
    // Initialize
    SimplMesh mesh;
    mesh.V = src.verts;
    mesh.F = src.faces;
    int nV = (int)mesh.V.size();
    int nF = (int)mesh.F.size();
    if (targetTriangles >= nF)
        return mesh;

    // Per-vertex quadrics
    std::vector<Matrix4d> Q(nV, Matrix4d::Zero());
    std::vector<std::vector<int>> vertFaces(nV);
    for (int fi = 0; fi < nF; ++fi)
    {
        auto f = mesh.F[fi];
        Vector3d a = mesh.V[f[0]], b = mesh.V[f[1]], c = mesh.V[f[2]];
        Matrix4d K = planeQuadric(a, b, c);
        for (int j = 0; j < 3; ++j)
        {
            Q[f[j]] += K;
            vertFaces[f[j]].push_back(fi);
        }
    }

    // Build edge set
    std::unordered_set<EdgeKey, EdgeKeyHash> edges;
    edges.reserve(nF * 3);
    for (auto &f : mesh.F)
    {
        edges.insert(EdgeKey(f[0], f[1]));
        edges.insert(EdgeKey(f[1], f[2]));
        edges.insert(EdgeKey(f[2], f[0]));
    }

    // Helper: compute optimal position for pair i,j and collapse cost
    auto computePair = [&](int i, int j, Vector3d &optPos, double &cost)
    {
        // std::cerr << "[enter] computePair i=" << i << " j=" << j << "\n";
        Matrix4d Qm = Q[i] + Q[j];
        // Build 3x3 and 3x1 to try solving for minimizer
        Eigen::Matrix3d A;
        A << Qm(0, 0), Qm(0, 1), Qm(0, 2),
            Qm(1, 0), Qm(1, 1), Qm(1, 2),
            Qm(2, 0), Qm(2, 1), Qm(2, 2);
        Eigen::Vector3d b;
        b << -Qm(0, 3), -Qm(1, 3), -Qm(2, 3);
        bool solved = false;
        Vector3d v;
        if (std::fabs(A.determinant()) > 1e-12)
        {
            v = A.fullPivLu().solve(b);
            solved = true;
        }
        else
        {
            // fallback to midpoint
            v = 0.5 * (mesh.V[i] + mesh.V[j]);
        }
        Vector4d vh;
        vh << v(0), v(1), v(2), 1.0;
        cost = vh.transpose() * Qm * vh;
        optPos = v;
    };

    // Priority queue for edges
    struct PQItem
    {
        int a, b;
        double cost;
        Vector3d pos;
        bool operator<(PQItem const &o) const { return cost > o.cost; } // min-heap
    };
    std::priority_queue<PQItem> pq;

    // Build adjacency
    std::vector<std::unordered_set<int>> adj(nV);
    for (auto &e : edges)
    {
        adj[e.a].insert(e.b);
        adj[e.b].insert(e.a);
    }

    // compute initial edge costs
    for (auto &e : edges)
    {
        Vector3d opt;
        double c;
        computePair(e.a, e.b, opt, c);
        pq.push({e.a, e.b, c, opt});
    }

    // Track alive vertices and face validity
    std::vector<char> aliveV(nV, 1);
    std::vector<char> aliveF(nF, 1);

    int currentTriangles = nF;
    int iter = 0;
    const int MAX_ITERS = nF * 10; // safety
    while (currentTriangles > targetTriangles && !pq.empty() && iter++ < MAX_ITERS)
    {
        PQItem top = pq.top();
        pq.pop();
        int a = top.a, b = top.b;
        if (!(a >= 0 && b >= 0 && a < nV && b < nV))
            continue;
        if (!aliveV[a] || !aliveV[b])
            continue;

        // Validate that a and b are still adjacent
        if (adj[a].find(b) == adj[a].end())
            continue;

        // Recompute cost to be safe (lazy updates)
        Vector3d opt;
        double cost;
        computePair(a, b, opt, cost);
        if (std::abs(cost - top.cost) > 1e-9)
        {
            // outdated: push updated and skip
            pq.push({a, b, cost, opt});
            continue;
        }

        // Perform collapse: we'll merge b into a, set position to opt
        mesh.V[a] = opt;
        Q[a] = Q[a] + Q[b];
        aliveV[b] = 0;

        // Replace b by a in faces; remove degenerate faces
        int removedFaces = 0;
        for (int fi = 0; fi < (int)mesh.F.size(); ++fi)
        {
            if (!aliveF[fi])
                continue;
            auto &f = mesh.F[fi];
            bool used = false;
            for (int k = 0; k < 3; ++k)
                if (f[k] == b)
                {
                    f[k] = a;
                    used = true;
                }
            // check degenerate
            if (f[0] == f[1] || f[1] == f[2] || f[2] == f[0])
            {
                aliveF[fi] = 0;
                removedFaces++;
            }
        }
        currentTriangles -= removedFaces;
        // publish progress to any watcher
        g_simpl_currentTriangles.store(currentTriangles);

        // rebuild adjacency for affected vertex a (and neighbors)
        std::unordered_set<int> newAdj;
        for (int fi = 0; fi < (int)mesh.F.size(); ++fi)
        {
            if (!aliveF[fi])
                continue;
            auto &f = mesh.F[fi];
            for (int k = 0; k < 3; ++k)
            {
                if (f[k] == a)
                {
                    newAdj.insert(f[(k + 1) % 3]);
                    newAdj.insert(f[(k + 2) % 3]);
                }
            }
        }
        // remove self-loop
        newAdj.erase(a);
        // Clear old adjacency entries pointing to b
        for (int v = 0; v < nV; ++v)
        {
            adj[v].erase(b);
        }
        // assign new adjacency for a
        adj[a] = std::move(newAdj);
        // remove adjacency for b
        adj[b].clear();

        // push updated edges adjacent to 'a' to pq
        for (int nb : adj[a])
        {
            if (!aliveV[nb])
                continue;
            Vector3d opt2;
            double cost2;
            computePair(a, nb, opt2, cost2);
            pq.push({a, nb, cost2, opt2});
        }

        // Also push edges between neighbors (they were unaffected mostly)
    }

    // Build final mesh (compact vertices)
    std::vector<int> remap(nV, -1);
    std::vector<Vector3d> newV;
    newV.reserve(nV);
    for (int i = 0; i < nV; ++i)
        if (aliveV[i])
        {
            remap[i] = (int)newV.size();
            newV.push_back(mesh.V[i]);
        }
    std::vector<std::array<int, 3>> newF;
    newF.reserve(currentTriangles);
    for (int fi = 0; fi < (int)mesh.F.size(); ++fi)
    {
        if (!aliveF[fi])
            continue;
        auto f = mesh.F[fi];
        int a = remap[f[0]], b = remap[f[1]], c = remap[f[2]];
        if (a < 0 || b < 0 || c < 0)
            continue;
        if (a == b || b == c || c == a)
            continue;
        newF.push_back({a, b, c});
    }
    SimplMesh out;
    out.V = std::move(newV);
    out.F = std::move(newF);
    return out;
}

// ---------- Raylib helpers to create Model from SimplMesh ----------
Model ModelFromSimplMesh(const SimplMesh &sm)
{
    std::cerr << "[enter] ModelFromSimplMesh: verts=" << sm.V.size() << " faces=" << sm.F.size() << "\n";
    Mesh mesh = {0};
    int vcount = (int)sm.V.size();
    int tcount = (int)sm.F.size();
    mesh.vertexCount = vcount;
    // allocate arrays
    mesh.vertices = (float *)RL_MALLOC(vcount * 3 * sizeof(float));
    mesh.normals = (float *)RL_MALLOC(vcount * 3 * sizeof(float));
    mesh.texcoords = (float *)RL_MALLOC(vcount * 2 * sizeof(float));
    mesh.colors = nullptr;
    mesh.indices = (unsigned short *)RL_MALLOC(tcount * 3 * sizeof(unsigned short));
    mesh.triangleCount = tcount;
    // fill vertices & simple normals (compute per-face normals -> accumulate)
    std::vector<Vector3d> accnorm(vcount, Vector3d::Zero());
    for (int i = 0; i < vcount; ++i)
    {
        mesh.vertices[i * 3 + 0] = (float)sm.V[i](0);
        mesh.vertices[i * 3 + 1] = (float)sm.V[i](1);
        mesh.vertices[i * 3 + 2] = (float)sm.V[i](2);

        mesh.texcoords[i * 2 + 0] = 0.0f;
        mesh.texcoords[i * 2 + 1] = 0.0f;
    }

    for (int i = 0; i < tcount; ++i)
    {
        auto f = sm.F[i];
        int a = f[0], b = f[1], c = f[2];
        Vector3d A = sm.V[a], B = sm.V[b], C = sm.V[c];
        Vector3d n = (B - A).cross(C - A);
        accnorm[a] += n;
        accnorm[b] += n;
        accnorm[c] += n;
        mesh.indices[i * 3 + 0] = (unsigned short)a;
        mesh.indices[i * 3 + 1] = (unsigned short)b;
        mesh.indices[i * 3 + 2] = (unsigned short)c;
    }
    for (int i = 0; i < vcount; ++i)
    {
        Vector3d n = accnorm[i];
        if (n.norm() < 1e-9)
            n = Vector3d(0, 1, 0);
        n.normalize();
        mesh.normals[i * 3 + 0] = (float)n(0);
        mesh.normals[i * 3 + 1] = (float)n(1);
        mesh.normals[i * 3 + 2] = (float)n(2);
    }
    UploadMesh(&mesh, false);
    Model model = LoadModelFromMesh(mesh);
    // Free CPU arrays (raylib duplicates to GPU when UploadMesh is used)
    RL_FREE(mesh.vertices);
    RL_FREE(mesh.normals);
    RL_FREE(mesh.texcoords);
    RL_FREE(mesh.indices);
    return model;
}

// Save simplified mesh to OBJ (creates parent directories)
void SaveOBJ(const SimplMesh &mesh, const std::string &path)
{
    std::cerr << "[enter] SaveOBJ: " << path << "\n";
    try
    {
        fs::path p(path);
        if (p.has_parent_path())
            fs::create_directories(p.parent_path());
    }
    catch (const std::exception &e)
    {
        std::cerr << "Failed to create directories for " << path << ": " << e.what() << "\n";
        // continue and try to open the file anyway
    }

    std::ofstream ofs(path);
    if (!ofs.is_open())
    {
        std::cerr << "Failed to save OBJ: " << path << "\n";
        return;
    }

    for (auto &v : mesh.V)
        ofs << "v " << v(0) << " " << v(1) << " " << v(2) << "\n";
    for (auto &f : mesh.F)
        ofs << "f " << (f[0] + 1) << " " << (f[1] + 1) << " " << (f[2] + 1) << "\n";

    ofs.close();
    std::cerr << "Saved simplified OBJ to " << path << "\n";
}

// ---------- Utility: compute bounding box center and scale ----------
BoundingBox ComputeBounds(const MeshData &m)
{
    std::cerr << "[enter] ComputeBounds\n";
    BoundingBox box;
    if (m.verts.empty())
    {
        box.min = {0, 0, 0};
        box.max = {0, 0, 0};
        return box;
    }
    Vector3d v0 = m.verts[0];
    Vector3 minv = {(float)v0(0), (float)v0(1), (float)v0(2)};
    Vector3 maxv = minv;
    for (auto &vv : m.verts)
    {
        minv.x = std::min(minv.x, (float)vv(0));
        minv.y = std::min(minv.y, (float)vv(1));
        minv.z = std::min(minv.z, (float)vv(2));
        maxv.x = std::max(maxv.x, (float)vv(0));
        maxv.y = std::max(maxv.y, (float)vv(1));
        maxv.z = std::max(maxv.z, (float)vv(2));
    }
    box.min = minv;
    box.max = maxv;
    return box;
}

// ---------- Main ----------
int main(int argc, char **argv)
{
    std::cerr << "[enter] main argc=" << argc << "\n";
    std::string path = "model.obj";
    if (argc >= 2)
        path = argv[1];

    MeshData src;
    if (!LoadOBJ(path, src))
    {
        std::cerr << "Usage: " << argv[0] << " path/to/model.obj\n";
        return 1;
    }
    std::cerr << "Loaded model: " << src.verts.size() << " verts, " << src.faces.size() << " faces.\n";
    std::cerr<<"normalizing model...\n";
    // Normalize the object to fit in [-1, 1] cube and center it at origin
    {
        BoundingBox box = ComputeBounds(src);
        Eigen::Vector3d minv((double)box.min.x, (double)box.min.y, (double)box.min.z);
        Eigen::Vector3d maxv((double)box.max.x, (double)box.max.y, (double)box.max.z);
        Eigen::Vector3d center_v = 0.5 * (minv + maxv);
        double maxDim = std::max({maxv(0) - minv(0), maxv(1) - minv(1), maxv(2) - minv(2)});
        double invScale = (maxDim < 1e-12) ? 1.0 : 1.0 / maxDim;
        for (auto &v : src.verts)
            v = (v - center_v) * invScale * 2.0; // normalize to roughly [-1,1]
        std::cerr << "Normalized model to roughly [-1,1] box (invScale=" << invScale << ")\n";
    }

    // Setup window
    const int screenW = 1400;
    const int screenH = 800;
    InitWindow(screenW, screenH, "QEM Simplify - original (left) vs simplified (right)");
    SetTargetFPS(30);
    std::cerr << "Initialized window " << screenW << "x" << screenH << "\n";


    // Load Phong shader (expects shaders/phong.vs and shaders/phong.fs to exist)
    Shader phong = LoadShader("shaders/phong.vs", "shaders/phong.fs");
    // Get uniform locations (cached once)
    int locViewPos = GetShaderLocation(phong, "viewPos");
    int locLightPos = GetShaderLocation(phong, "lightPos");
    int locLightColor = GetShaderLocation(phong, "lightColor");
    int locLightIntensity = GetShaderLocation(phong, "lightIntensity");
    int locBaseColor = GetShaderLocation(phong, "baseColor");
    // optional metallic uniform (0 = matte, 1 = metallic)
    int locMetallic = GetShaderLocation(phong, "metallic");

    // put a loading screen while we compute initial simplification
    ClearBackground(RAYWHITE);
    DrawText("Computing initial simplification...", 20, 20, 20, DARKGRAY);
    DrawText("Please wait.", 20, 50, 20, DARKGRAY);

    EndDrawing();

    
    
    // initial target triangles
    int targetTriangles = std::max(10, (int)src.faces.size() / 40); // start smaller
    // initialize simplified to the original mesh so we have something to draw while worker runs
    SimplMesh simplified;
    simplified.V = src.verts;
    simplified.F = src.faces;
    // convert src to SimplMesh for ModelFromSimplMesh
    SimplMesh srcSM;
    srcSM.V = src.verts;
    srcSM.F = src.faces;
    Model modelOriginal = ModelFromSimplMesh(srcSM);
    Model modelSimpl = ModelFromSimplMesh(simplified);
    // Attach phong shader to models' first material (if present)
    if (modelOriginal.materialCount > 0)
        modelOriginal.materials[0].shader = phong;
    if (modelSimpl.materialCount > 0)
        modelSimpl.materials[0].shader = phong;

    // NOTE: runtime unloads removed — keep old models resident and unload only at exit

    // Launch initial background simplification (worker will compute and publish result)
    if (!g_simpl_running.load())
    {
        g_simpl_running.store(true);
        g_simpl_done.store(false);
        g_simpl_currentTriangles.store((int)src.faces.size());
        g_simpl_targetTriangles = std::max(4, targetTriangles);
        std::thread worker([src, t = g_simpl_targetTriangles]() mutable
                           {
                               SimplMesh res = simplifyQEM(src, t);
                               {
                                   std::lock_guard<std::mutex> lk(g_simpl_mutex);
                                   g_simpl_result.reset(new SimplMesh(std::move(res)));
                               }
                               g_simpl_done.store(true);
                               g_simpl_running.store(false);
                               SaveOBJ(*g_simpl_result, "outs_simple/simplified.obj");
                           });
        worker.detach();
    }

    BoundingBox bounds = ComputeBounds(src);
    Vector3 center = {(bounds.min.x + bounds.max.x) / 2.0f,
                      (bounds.min.y + bounds.max.y) / 2.0f,
                      (bounds.min.z + bounds.max.z) / 2.0f};
    float dimsx = bounds.max.x - bounds.min.x;
    float dimsy = bounds.max.y - bounds.min.y;
    float dimsz = bounds.max.z - bounds.min.z;
    float maxdim = std::max({dimsx, dimsy, dimsz});
    float scale = 2.0f / (maxdim + 1e-9f);
    // Clamp scale so models are reasonably sized on screen. Use a 1.0f maximum.
    const float MAX_SCALE = 1.0f; // set to 0.5f if you prefer smaller models
    if (scale > MAX_SCALE)
        scale = MAX_SCALE;

    Camera3D camera = {0};
    // Use a fixed camera positioned in front of the origin so normalized meshes are visible
    camera.position = {0.0f, 0.0f, 5.0f};
    camera.target = {0.0f, 0.0f, 0.0f};
    camera.up = {0.0f, 1.0f, 0.0f};
    camera.fovy = 45.0f;
    camera.projection = CAMERA_PERSPECTIVE;

    // Two suns (left and right) placed in scene (initialize movement state)
    const float MODEL_X_OFFSET = 1.2f; // used when drawing models at +/- offset
    Vector3 leftModelOffset = {-MODEL_X_OFFSET, 0.0f, 0.0f};
    Vector3 rightModelOffset = {MODEL_X_OFFSET, 0.0f, 0.0f};

    auto mirrorPosition = [&](const Vector3 &srcPos, bool fromLeftToRight) -> Vector3
    {
        // map world position from one half to the other preserving model-local coordinates
        Vector3 fromOffset = fromLeftToRight ? leftModelOffset : rightModelOffset;
        Vector3 toOffset = fromLeftToRight ? rightModelOffset : leftModelOffset;
        Vector3 local;
        local.x = (srcPos.x - fromOffset.x) / scale;
        local.y = (srcPos.y - fromOffset.y) / scale;
        local.z = (srcPos.z - fromOffset.z) / scale;
        Vector3 out;
        out.x = toOffset.x + local.x * scale;
        out.y = toOffset.y + local.y * scale;
        out.z = toOffset.z + local.z * scale;
        return out;
    };

    Light sunL; // left-half sun
    sunL.position = Vector3Add(leftModelOffset, (Vector3){0.0f, 1.0f, 1.0f});
    sunL.startPosition = sunL.position;
    sunL.targetPosition = sunL.position;
    sunL.moveStartTime = 0.0;
    sunL.moveDuration = 0.3f;
    sunL.moving = false;
    sunL.color = YELLOW;
    sunL.intensity = 1.5f;
    sunL.active = true;

    Light sunR; // right-half sun (mirror of left)
    sunR.position = mirrorPosition(sunL.position, true);
    sunR.startPosition = sunR.position;
    sunR.targetPosition = sunR.position;
    sunR.moveStartTime = 0.0;
    sunR.moveDuration = sunL.moveDuration;
    sunR.moving = false;
    sunR.color = YELLOW;
    sunR.intensity = sunL.intensity;
    sunR.active = true;

    float camYaw = 0.0f, camPitch = 0.0f;
    float camRadius = 3.0f;

    // Helper to re-create simplified model when targetTriangles change
    auto recomputeSimpl = [&]()
    {
        // If a simplification is already running, ignore the request
        if (g_simpl_running.load())
        {
            std::cerr << "Simplification already running, ignoring request.\n";
            return;
        }
        std::cerr << "[enter] recomputeSimpl (lambda) targetTriangles=" << targetTriangles << "\n";
        // Launch worker thread to compute simplified mesh (CPU-only). GPU work will be done on main thread when ready.
        g_simpl_running.store(true);
        g_simpl_done.store(false);
        g_simpl_currentTriangles.store((int)src.faces.size());
        g_simpl_targetTriangles = std::max(4, targetTriangles);
        std::thread worker([src, t = g_simpl_targetTriangles]() mutable
                           {
            // compute in worker
            SimplMesh res = simplifyQEM(src, t);
            // store result
            {
                std::lock_guard<std::mutex> lk(g_simpl_mutex);
                g_simpl_result.reset(new SimplMesh(std::move(res)));
            }
            SaveOBJ(*g_simpl_result, "outs_simple/simplified.obj");
            // signal done
            g_simpl_done.store(true);
            g_simpl_running.store(false); });
        worker.detach();
    };

    // initial recompute done above
    bool showWire = false;

    while (!WindowShouldClose())
    {
        // Input (movement/orbiting disabled for stability)

        // WASD/QE will pan the scene center (so orbiting logic uses the moved center)
        float moveSpeed = 0.02f;
        // compute forward/right in XZ plane from camYaw
        Vector3 forwardDir = {sinf(camYaw), 0.0f, cosf(camYaw)};
        Vector3 rightDir = {cosf(camYaw), 0.0f, -sinf(camYaw)};
        if (IsKeyDown(KEY_S))
        {
            center.x += forwardDir.x * moveSpeed;
            center.z += forwardDir.z * moveSpeed;
        }
        if (IsKeyDown(KEY_W))
        {
            center.x -= forwardDir.x * moveSpeed;
            center.z -= forwardDir.z * moveSpeed;
        }
        if (IsKeyDown(KEY_A))
        {
            center.x -= rightDir.x * moveSpeed;
            center.z -= rightDir.z * moveSpeed;
        }
        if (IsKeyDown(KEY_D))
        {
            center.x += rightDir.x * moveSpeed;
            center.z += rightDir.z * moveSpeed;
        }
        if (IsKeyDown(KEY_Q))
            center.y += moveSpeed;
        if (IsKeyDown(KEY_E))
            center.y -= moveSpeed;

        if (IsKeyDown(KEY_RIGHT))
            camYaw += 0.8f * GetFrameTime();
        if (IsKeyDown(KEY_LEFT))
            camYaw -= 0.8f * GetFrameTime();
        if (IsKeyDown(KEY_UP))
            camPitch += 0.8f * GetFrameTime();
        if (IsKeyDown(KEY_DOWN))
            camPitch -= 0.8f * GetFrameTime();

        float wheel = GetMouseWheelMove();
        if (wheel != 0.0f)
            camRadius *= (wheel > 0 ? 0.9f : 1.1f);
        camRadius = std::max(0.2f, std::min(50.0f, camRadius));
        

        // +- to change target triangle count
        if (IsKeyPressed(KEY_KP_ADD) || IsKeyPressed(KEY_EQUAL))
        {
            targetTriangles = std::min((int)src.faces.size(), targetTriangles + 10);
        }
        if (IsKeyPressed(KEY_KP_SUBTRACT) || IsKeyPressed(KEY_MINUS))
        {
            targetTriangles = std::max(4, targetTriangles - 10);
        }
        if (IsKeyPressed(KEY_R))
        {
            recomputeSimpl();
        }
        if (IsKeyPressed(KEY_SPACE))
            showWire = !showWire;

        // Update camera orbit around center
        camera.position.x = center.x + camRadius * sinf(camYaw) * cosf(camPitch);
        camera.position.y = center.y + camRadius * sinf(camPitch);
        camera.position.z = center.z + camRadius * cosf(camYaw) * cosf(camPitch);
        camera.target = center;

        // Place or move the light with the mouse
        Vector2 mouse = GetMousePosition();
        Ray ray = GetMouseRay(mouse, camera);

        if (IsMouseButtonPressed(MOUSE_LEFT_BUTTON))
        {
            // Determine which half was clicked and set both suns to matching local positions
            Vector2 mpos = GetMousePosition();
            bool clickedLeft = (mpos.x < screenW * 0.5f);
            Vector3 newPos = Vector3Add(camera.position, Vector3Scale(ray.direction, 3.0f));

            if (clickedLeft)
            {
                // set left sun to newPos and mirror to right
                sunL.startPosition = sunL.position;
                sunL.targetPosition = newPos;
                sunL.moveStartTime = GetTime();
                sunL.moving = true;
                sunL.active = true;

                sunR.startPosition = sunR.position;
                sunR.targetPosition = mirrorPosition(newPos, true);
                sunR.moveStartTime = sunL.moveStartTime;
                sunR.moving = true;
                sunR.active = true;
            }
            else
            {
                // clicked right: mirror to left
                sunR.startPosition = sunR.position;
                sunR.targetPosition = newPos;
                sunR.moveStartTime = GetTime();
                sunR.moving = true;
                sunR.active = true;

                sunL.startPosition = sunL.position;
                sunL.targetPosition = mirrorPosition(newPos, false);
                sunL.moveStartTime = sunR.moveStartTime;
                sunL.moving = true;
                sunL.active = true;
            }
        }

        // Ctrl + mouse wheel = move light in Z (along view ray) with smooth transition
        float mwheel = GetMouseWheelMove();
        if (IsKeyDown(KEY_LEFT_CONTROL) || IsKeyDown(KEY_RIGHT_CONTROL))
        {
            if (fabsf(mwheel) > 0.01f)
            {
                Vector2 mpos = GetMousePosition();
                bool overLeft = (mpos.x < screenW * 0.5f);
                Vector3 delta = Vector3Scale(ray.direction, mwheel * 0.5f);

                if (overLeft)
                {
                    Vector3 newTargetL = Vector3Add(sunL.targetPosition, delta);
                    sunL.startPosition = sunL.position;
                    sunL.targetPosition = newTargetL;
                    sunL.moveStartTime = GetTime();
                    sunL.moving = true;

                    sunR.startPosition = sunR.position;
                    sunR.targetPosition = mirrorPosition(newTargetL, true);
                    sunR.moveStartTime = sunL.moveStartTime;
                    sunR.moving = true;
                }
                else
                {
                    Vector3 newTargetR = Vector3Add(sunR.targetPosition, delta);
                    sunR.startPosition = sunR.position;
                    sunR.targetPosition = newTargetR;
                    sunR.moveStartTime = GetTime();
                    sunR.moving = true;

                    sunL.startPosition = sunL.position;
                    sunL.targetPosition = mirrorPosition(newTargetR, false);
                    sunL.moveStartTime = sunR.moveStartTime;
                    sunL.moving = true;
                }
            }
        }

        // Update sun movement (smooth ease-in-out over moveDuration) for left and right suns
        auto updateSun = [&](Light &s)
        {
            if (!s.moving)
                return;
            double now = GetTime();
            float t = (float)((now - s.moveStartTime) / s.moveDuration);
            if (t >= 1.0f)
            {
                s.position = s.targetPosition;
                s.moving = false;
            }
            else if (t <= 0.0f)
            {
                // no-op
            }
            else
            {
                float e = easeInOutCubic(t);
                s.position.x = s.startPosition.x + (s.targetPosition.x - s.startPosition.x) * e;
                s.position.y = s.startPosition.y + (s.targetPosition.y - s.startPosition.y) * e;
                s.position.z = s.startPosition.z + (s.targetPosition.z - s.startPosition.z) * e;
            }
        };

        updateSun(sunL);
        updateSun(sunR);

        // RENDER
        BeginDrawing();

        BeginMode3D(camera);
        ClearBackground((Color){0, 255, 0, 255}); // pure green

        // Update shader uniforms and draw models using the phong shader
        // Prepare common uniform data
        float viewPos[3] = {camera.position.x, camera.position.y, camera.position.z};
        float baseColorOrig[3] = {0.2f, 0.4f, 1.0f};  // bluish
        float baseColorSimpl[3] = {1.0f, 0.3f, 0.3f}; // reddish

        // Set view uniform once
        SetShaderValue(phong, locViewPos, viewPos, SHADER_UNIFORM_VEC3);

        // --- Left model lighting ---
        float lightPosL[3] = {sunL.position.x, sunL.position.y, sunL.position.z};
        float lightColorL[3] = {sunL.color.r / 255.0f, sunL.color.g / 255.0f, sunL.color.b / 255.0f};
        SetShaderValue(phong, locLightPos, lightPosL, SHADER_UNIFORM_VEC3);
        SetShaderValue(phong, locLightColor, lightColorL, SHADER_UNIFORM_VEC3);
        SetShaderValue(phong, locLightIntensity, &sunL.intensity, SHADER_UNIFORM_FLOAT);

        // Draw original (left) with base color uniform
        SetShaderValue(phong, locBaseColor, baseColorOrig, SHADER_UNIFORM_VEC3);
        // For left (matte)
        float metalL = 0.0f;
        if (locMetallic != -1) SetShaderValue(phong, locMetallic, &metalL, SHADER_UNIFORM_FLOAT);
        DrawModelEx(modelOriginal, {-MODEL_X_OFFSET, 0.0f, 0.0f}, {0, 1, 0}, 0.0f, {scale, scale, scale}, WHITE);
        if (showWire)
            DrawModelWires(modelOriginal, {-MODEL_X_OFFSET, 0.0f, 0.0f}, scale, BLACK);

        // --- Right model lighting ---
        float lightPosR[3] = {sunR.position.x, sunR.position.y, sunR.position.z};
        float lightColorR[3] = {sunR.color.r / 255.0f, sunR.color.g / 255.0f, sunR.color.b / 255.0f};
        SetShaderValue(phong, locLightPos, lightPosR, SHADER_UNIFORM_VEC3);
        SetShaderValue(phong, locLightColor, lightColorR, SHADER_UNIFORM_VEC3);
        SetShaderValue(phong, locLightIntensity, &sunR.intensity, SHADER_UNIFORM_FLOAT);

        // Draw simplified (right) with different base color
        SetShaderValue(phong, locBaseColor, baseColorSimpl, SHADER_UNIFORM_VEC3);
        // For right (metallic)
        float metalR = 1.0f;
        if (locMetallic != -1) SetShaderValue(phong, locMetallic, &metalR, SHADER_UNIFORM_FLOAT);
        DrawModelEx(modelSimpl, {MODEL_X_OFFSET, 0.0f, 0.0f}, {0, 1, 0}, 0.0f, {scale, scale, scale}, WHITE);
        if (showWire)
            DrawModelWires(modelSimpl, {MODEL_X_OFFSET, 0.0f, 0.0f}, scale, BLACK);

        // If a background simplification finished, finalize it on the main thread (GPU work)
        if (g_simpl_done.exchange(false)) // atomically reset flag
        {
            std::unique_ptr<SimplMesh> tmp;
            {
                std::lock_guard<std::mutex> lk(g_simpl_mutex);
                tmp = std::move(g_simpl_result);
            }
            if (tmp)
            {
                // Create new model (uploads to VRAM) and attach shader.
                Model newModel = ModelFromSimplMesh(*tmp);
                if (newModel.materialCount > 0) newModel.materials[0].shader = phong;

                // Swap: replace the active simplified model reference. Keep old models resident.
                modelSimpl = newModel;
                simplified = std::move(*tmp);
                SaveOBJ(simplified, "outs_simple/simplified.obj");
            }
        }

        // Draw the lights as flaming suns (left and right)
        if (sunL.active)
        {
            Color flame = FlameColor(GetTime());
            DrawSphere(sunL.position, 0.15f, flame);
            Color halo = flame; halo.a = 80;
            DrawSphereWires(sunL.position, 0.3f + 0.05f * sinf(GetTime() * 10.0f), 16, 16, halo);
        }
        if (sunR.active)
        {
            Color flame = FlameColor(GetTime());
            DrawSphere(sunR.position, 0.15f, flame);
            Color halo = flame; halo.a = 80;
            DrawSphereWires(sunR.position, 0.3f + 0.05f * sinf(GetTime() * 10.0f), 16, 16, halo);
        }

        // Grid and axes
        DrawGrid(10, 1.0f);

        // If simplification is running, draw a simple loading overlay with progress
        if (g_simpl_running.load())
        {
            int cur = g_simpl_currentTriangles.load();
            int tgt = g_simpl_targetTriangles;
            float pct = 0.0f;
            if (tgt > 0)
                pct = (float)(std::max(0, std::min(cur, tgt))) / (float)std::max(1, tgt);
            int barW = 400;
            int barH = 20;
            int bx = (screenW - barW) / 2;
            int by = (screenH - barH) / 2;
            // semi-transparent background
            DrawRectangle(0, 0, screenW, screenH, Fade(BLACK, 0.5f));
            DrawText("Simplifying mesh...", bx, by - 30, 20, RAYWHITE);
            DrawRectangleLines(bx, by, barW, barH, WHITE);
            DrawRectangle(bx + 2, by + 2, (int)((barW - 4) * (1.0f - pct)), barH - 4, GREEN);
            DrawText(TextFormat("Triangles: %d -> %d", cur, tgt), bx, by + barH + 8, 14, RAYWHITE);
        }

        EndMode3D();

        // HUD
        DrawText("Left: original   Right: simplified", 10, 10, 20, DARKGRAY);
        DrawText(TextFormat("Original triangles: %d", (int)src.faces.size()), 10, 40, 16, DARKGRAY);
        DrawText(TextFormat("Simplified triangles: %d (target %d)", (int)simplified.F.size(), targetTriangles), 10, 60, 16, DARKGRAY);
        DrawText("Controls: WASD QE move camera, arrows rotate, mouse wheel zoom", 10, 90, 14, GRAY);
        DrawText("Press +/- to change target triangles, R to re-simplify, Space toggle wireframe", 10, 110, 14, GRAY);
        DrawText("Left click = place sun | Ctrl+scroll = move sun depth", 10, 130, 14, ORANGE);
        DrawFPS(screenW - 90, 10);

        EndDrawing();

        // (no runtime unloads — old models are kept resident until program exit)
    }

    // Cleanup
    UnloadModel(modelOriginal);
    UnloadModel(modelSimpl);
    // Unload phong shader
    UnloadShader(phong);
    CloseWindow();
    return 0;
}
