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
#include <random>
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

// Decomposition + nesting globals
static std::atomic<bool> g_decomp_running(false);
static std::atomic<int> g_decomp_progress(0); // stage/progress indicator
static std::mutex g_decomp_mutex;
static std::string g_decomp_lastOutput; // path to last SVG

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

// ---------- Decompose (panelization) + 2D nesting (simple heuristic) ----------
struct P2 { double x, y; };

// 2D cross
static double cross2(const P2 &a, const P2 &b, const P2 &c)
{
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

// Monotone chain convex hull (unique points expected)
static std::vector<P2> convexHull(std::vector<P2> pts)
{
    std::vector<P2> H;
    if (pts.size() <= 1) return pts;
    std::sort(pts.begin(), pts.end(), [](const P2 &a, const P2 &b) { if (a.x != b.x) return a.x < b.x; return a.y < b.y; });
    // lower
    for (auto &p : pts)
    {
        while (H.size() >= 2 && cross2(H[H.size()-2], H[H.size()-1], p) <= 0) H.pop_back();
        H.push_back(p);
    }
    // upper
    size_t lower_size = H.size();
    for (int i = (int)pts.size()-2; i >= 0; --i)
    {
        auto &p = pts[i];
        while (H.size() > lower_size && cross2(H[H.size()-2], H[H.size()-1], p) <= 0) H.pop_back();
        H.push_back(p);
    }
    if (!H.empty()) H.pop_back();
    return H;
}

// Decompose simplified mesh into panels by region-growing using face normal similarity
static std::vector<std::vector<int>> decomposeToPanels(const SimplMesh &sm, double angleThresholdDeg = 30.0)
{
    int F = (int)sm.F.size();
    std::vector<Vector3d> fnorm(F);
    for (int i = 0; i < F; ++i)
    {
        auto f = sm.F[i];
        Vector3d A = sm.V[f[0]], B = sm.V[f[1]], C = sm.V[f[2]];
        Vector3d n = (B - A).cross(C - A);
        double nl = n.norm();
        if (nl < 1e-12) n = Vector3d(0,1,0); else n /= nl;
        fnorm[i] = n;
    }
    // build edge->faces map
    std::unordered_map<std::size_t, std::vector<int>> edgeToFaces;
    auto edgeHashPair = [&](int a, int b) -> std::size_t {
        if (a > b) std::swap(a,b);
        return ( (std::size_t)a << 32 ) ^ (std::size_t)b;
    };
    for (int fi = 0; fi < F; ++fi)
    {
        auto f = sm.F[fi];
        edgeToFaces[edgeHashPair(f[0], f[1])].push_back(fi);
        edgeToFaces[edgeHashPair(f[1], f[2])].push_back(fi);
        edgeToFaces[edgeHashPair(f[2], f[0])].push_back(fi);
    }

    std::vector<int> assign(F, -1);
    std::vector<std::vector<int>> panels;
    double cosThresh = cos(angleThresholdDeg * M_PI / 180.0);
    for (int f0 = 0; f0 < F; ++f0)
    {
        if (assign[f0] != -1) continue;
        int pid = (int)panels.size();
        panels.emplace_back();
        // BFS
        std::vector<int> q; q.push_back(f0); assign[f0] = pid;
        for (size_t qi = 0; qi < q.size(); ++qi)
        {
            int f = q[qi];
            panels[pid].push_back(f);
            // for each edge of f, find adjacent faces
            auto fidx = sm.F[f];
            std::array<std::pair<int,int>,3> edges = { std::make_pair(fidx[0], fidx[1]), std::make_pair(fidx[1], fidx[2]), std::make_pair(fidx[2], fidx[0]) };
            for (auto &e : edges)
            {
                auto it = edgeToFaces.find(edgeHashPair(e.first, e.second));
                if (it == edgeToFaces.end()) continue;
                for (int nb : it->second)
                {
                    if (assign[nb] != -1) continue;
                    // compare normals
                    double dot = fnorm[f].dot(fnorm[nb]);
                    if (dot >= cosThresh)
                    {
                        assign[nb] = pid;
                        q.push_back(nb);
                    }
                }
            }
        }
    }
    return panels;
}

// Project a set of 3D points to a plane and return 2D coords and convex hull
static void projectPanelTo2D(const SimplMesh &sm, const std::vector<int> &faces, std::vector<P2> &out_pts, std::vector<P2> &out_hull)
{
    std::unordered_set<int> verts;
    for (int fi : faces)
    {
        auto f = sm.F[fi]; verts.insert(f[0]); verts.insert(f[1]); verts.insert(f[2]);
    }
    // compute centroid and average normal
    Vector3d centroid = Vector3d::Zero();
    Vector3d avgN = Vector3d::Zero();
    std::vector<int> vidx; vidx.reserve(verts.size());
    for (int v : verts) { centroid += sm.V[v]; vidx.push_back(v); }
    centroid /= (double)vidx.size();
    for (int fi : faces)
    {
        auto f = sm.F[fi];
        Vector3d A = sm.V[f[0]], B = sm.V[f[1]], C = sm.V[f[2]];
        Vector3d n = (B - A).cross(C - A);
        double nl = n.norm(); if (nl < 1e-12) n = Vector3d(0,1,0); else n /= nl;
        avgN += n;
    }
    double nl = avgN.norm(); if (nl < 1e-12) avgN = Vector3d(0,1,0); else avgN /= nl;
    // build local basis u,v
    Vector3d up;
    if (std::fabs(avgN.z()) < 0.9) up = Vector3d(0,0,1); else up = Vector3d(0,1,0);
    Vector3d u = avgN.cross(up); u.normalize();
    Vector3d v = avgN.cross(u); v.normalize();
    out_pts.clear(); out_pts.reserve(vidx.size());
    for (int vid : vidx)
    {
        Vector3d p = sm.V[vid];
        P2 q; q.x = (p - centroid).dot(u); q.y = (p - centroid).dot(v);
        out_pts.push_back(q);
    }
    out_hull = convexHull(out_pts);
}

// Flatten a panel (set of faces) into a non-overlapping triangle net by building a spanning tree
// and rotating child faces into the root face's plane around shared edges. Output per-triangle 2D coords.
static void flattenPanelToNet(const SimplMesh &sm, const std::vector<int> &faces, std::vector<std::array<P2,3>> &out_tris)
{
    out_tris.clear();
    if (faces.empty()) return;
    int F = (int)sm.F.size();
    // Build edge->faces map
    auto edgeKey = [&](int a, int b) -> std::uint64_t { if (a>b) std::swap(a,b); return ( (std::uint64_t)a<<32 ) | (std::uint64_t)b; };
    std::unordered_map<std::uint64_t, std::vector<int>> edgeToFaces;
    for (int fi : faces)
    {
        auto f = sm.F[fi];
        edgeToFaces[edgeKey(f[0],f[1])].push_back(fi);
        edgeToFaces[edgeKey(f[1],f[2])].push_back(fi);
        edgeToFaces[edgeKey(f[2],f[0])].push_back(fi);
    }
    // adjacency
    std::unordered_map<int, std::vector<int>> adj;
    for (auto &kv : edgeToFaces)
    {
        auto &v = kv.second;
        for (size_t i=0;i<v.size();++i) for (size_t j=i+1;j<v.size();++j)
        {
            adj[v[i]].push_back(v[j]); adj[v[j]].push_back(v[i]);
        }
    }
    // pick root face
    int root = faces[0];
    // compute root face plane basis
    auto rf = sm.F[root];
    Vector3d A = sm.V[rf[0]], B = sm.V[rf[1]], C = sm.V[rf[2]];
    Vector3d nroot = (B-A).cross(C-A); nroot.normalize();
    Vector3d up = (std::fabs(nroot.z()) < 0.9) ? Vector3d(0,0,1) : Vector3d(0,1,0);
    Vector3d ux = nroot.cross(up); ux.normalize();
    Vector3d uy = nroot.cross(ux); uy.normalize();
    Vector3d origin = (A + B + C) / 3.0;

    // placed face transforms: store 3D coordinates of face vertices after unfolding
    std::unordered_map<int, std::array<Vector3d,3>> placed3d;
    // queue BFS
    std::queue<int> q; q.push(root);
    placed3d[root] = {A, B, C};
    std::unordered_set<int> inFaces(faces.begin(), faces.end());
    std::unordered_set<int> visited; visited.insert(root);
    while (!q.empty())
    {
        int f = q.front(); q.pop();
        auto fv = sm.F[f];
        auto p3 = placed3d[f];
        // for each neighbor
        for (int nb : adj[f])
        {
            if (visited.find(nb) != visited.end()) continue;
            if (inFaces.find(nb) == inFaces.end()) continue;
            // find shared edge between f and nb
            auto nbv = sm.F[nb];
            int sa=-1,sb=-1;
            for (int i=0;i<3;++i) for (int j=0;j<3;++j) if (fv[i]==nbv[j]) {
                int k = (i+1)%3; int l = (j+1)%3;
                if (fv[k]==nbv[l]) { sa=fv[i]; sb=fv[k]; }
            }
            if (sa==-1) { visited.insert(nb); q.push(nb); continue; }
            // compute 3D positions for nb by rotating it around shared edge to align with plane of f
            // get original positions
            Vector3d na = sm.V[sa], nbp = sm.V[sb];
            // find third vertex of nb
            int tc=-1; for (int t=0;t<3;++t) if (nbv[t]!=sa && nbv[t]!=sb) tc = nbv[t];
            Vector3d tcv = sm.V[tc];
            // compute normals
            auto fA = sm.V[fv[0]], fB = sm.V[fv[1]], fC = sm.V[fv[2]];
            Vector3d nf = (fB-fA).cross(fC-fA); if (nf.norm()>1e-12) nf.normalize();
            auto nA = sm.V[nbv[0]], nB = sm.V[nbv[1]], nC = sm.V[nbv[2]];
            Vector3d nn = (nB-nA).cross(nC-nA); if (nn.norm()>1e-12) nn.normalize();
            // axis and angle
            Vector3d axis = (nbp - na); if (axis.norm() < 1e-12) { visited.insert(nb); q.push(nb); continue; }
            axis.normalize();
            double dot = std::max(-1.0, std::min(1.0, (double)nf.dot(nn)));
            double ang = acos(dot);
            // determine rotation direction: rotate nn around axis by ang to align with nf
            // rotate tcv and other vertex positions around axis passing through na
            auto rotate_point = [&](const Vector3d &P, const Vector3d &O, const Vector3d &ax, double theta)->Vector3d
            {
                Vector3d v = P - O;
                Vector3d k = ax;
                Vector3d vrot = v * cos(theta) + k.cross(v) * sin(theta) + k * (k.dot(v)) * (1 - cos(theta));
                return O + vrot;
            };
            Vector3d tcv_rot = rotate_point(tcv, na, axis, ang);
            // Now transform shared edge endpoints into placed coordinates from parent (p3)
            // find mapping from original shared edge to placed shared edge
            Vector3d placed_sa, placed_sb;
            // locate positions of sa and sb in placed3d[f]
            for (int i=0;i<3;++i)
            {
                int vid = fv[i];
                if (vid==sa) placed_sa = p3[i];
                if (vid==sb) placed_sb = p3[i];
            }
            // original positions of sa/sb in source
            Vector3d orig_sa = na, orig_sb = nbp;
            // compute transform T that maps rotated orig points to placed points: translation + rotation in plane
            // compute 2D mapping by solving for rotation+scale in plane of placed face
            // Build local 2D coords for orig edge and rotated edge
            Vector3d e1 = orig_sb - orig_sa; Vector3d e2 = tcv - orig_sa; // before
            Vector3d r1 = placed_sb - placed_sa; // target edge
            // find rotation in 3D that maps orig edge to r1 direction and map rotated tc point accordingly
            // We'll compute scale factor along edge
            double len_orig = e1.norm(); double len_target = r1.norm(); double scale = (len_orig>1e-12)? (len_target/len_orig) : 1.0;
            Vector3d dir_orig = (len_orig>1e-12)? (e1 / len_orig) : Vector3d(1,0,0);
            Vector3d dir_target = (len_target>1e-12)? (r1 / len_target) : dir_orig;
            // rotation axis to rotate dir_orig to dir_target
            Vector3d rotAxis = dir_orig.cross(dir_target);
            double rotAxisLen = rotAxis.norm();
            double rotAngle = 0.0;
            if (rotAxisLen > 1e-12)
            {
                rotAxis.normalize();
                rotAngle = acos(std::max(-1.0,std::min(1.0,(double)dir_orig.dot(dir_target))));
            }
            // Rotate rotated tcv around orig_sa by rotAngle along rotAxis, then scale and translate to placed_sa
            Vector3d tcv2 = tcv_rot;
            if (rotAxisLen > 1e-12)
            {
                // Rodrigues on vector relative to orig_sa
                Vector3d v = tcv_rot - orig_sa;
                Vector3d k = rotAxis;
                Vector3d vrot = v * cos(rotAngle) + k.cross(v) * sin(rotAngle) + k * (k.dot(v)) * (1 - cos(rotAngle));
                tcv2 = orig_sa + vrot;
            }
            // scale around orig_sa
            Vector3d tcv3 = orig_sa + (tcv2 - orig_sa) * scale;
            // translation to placed
            Vector3d trans = placed_sa - (orig_sa * scale);
            Vector3d final0 = placed_sa;
            Vector3d final1 = placed_sb;
            Vector3d final2 = tcv3 + trans;
            placed3d[nb] = { final0, final1, final2 };
            visited.insert(nb);
            q.push(nb);
        }
    }
    // project all placed3d triangles into 2D using root's basis
    for (auto &kv : placed3d)
    {
        auto arr = kv.second;
        std::array<P2,3> tri2;
        for (int i=0;i<3;++i)
        {
            Vector3d p = arr[i];
            tri2[i].x = (p - origin).dot(ux);
            tri2[i].y = (p - origin).dot(uy);
        }
        out_tris.push_back(tri2);
    }
}

// Simple shelf-pack panels by their bounding boxes into sheets of size W x H (units same as projected coords)
static std::vector<std::vector<std::pair<int,P2>>> packPanels(const std::vector<std::pair<std::vector<P2>, std::vector<P2>>> &polys, double sheetW = 1000.0, double sheetH = 1000.0, double margin = 5.0)
{
    struct Item { int id; double w,h; };
    std::vector<Item> items;
    for (int i = 0; i < (int)polys.size(); ++i)
    {
        // compute bbox of hull
        const auto &hull = polys[i].second;
        double minx = 1e30, miny = 1e30, maxx=-1e30, maxy=-1e30;
        for (auto &p : hull) { minx = std::min(minx,p.x); miny = std::min(miny,p.y); maxx = std::max(maxx,p.x); maxy = std::max(maxy,p.y); }
        items.push_back({i, maxx-minx + 2*margin, maxy-miny + 2*margin});
    }
    // sort by height desc
    std::vector<int> order(items.size()); for (int i=0;i<(int)items.size();++i) order[i]=i;
    std::sort(order.begin(), order.end(), [&](int a, int b){ if (items[a].h!=items[b].h) return items[a].h>items[b].h; return items[a].w>items[b].w; });

    std::vector<std::vector<std::pair<int,P2>>> sheets; // per sheet: pairs (poly id, position)
    for (int idx : order)
    {
        auto it = items[idx];
        bool placed = false;
        for (int si = 0; si < (int)sheets.size(); ++si)
        {
            // compute current used area and try to append in a new row (naive)
            double usedW = 0, usedH = 0; // compute bounding box of current placements
            for (auto &pr : sheets[si]) { auto &poly = polys[pr.first].second; double minx=1e30,miny=1e30,maxx=-1e30,maxy=-1e30; for (auto &p:poly){minx=std::min(minx,p.x);miny=std::min(miny,p.y);maxx=std::max(maxx,p.x);maxy=std::max(maxy,p.y);} double w=maxx-minx,h=maxy-miny; usedW = std::max(usedW, pr.second.x + w); usedH = std::max(usedH, pr.second.y + h); }
            // attempt place at (0, usedH)
            if (it.w <= sheetW && usedH + it.h <= sheetH)
            {
                sheets[si].push_back({it.id, P2{0.0, usedH}});
                placed = true; break;
            }
        }
        if (!placed)
        {
            // new sheet
            sheets.emplace_back();
            sheets.back().push_back({it.id, P2{0.0, 0.0}});
        }
    }
    return sheets;
}

// Save panels as a simple SVG (polygons placed per packing result)
static void SavePanelsAsSVG(const std::string &path, const SimplMesh &sm, const std::vector<std::vector<int>> &panels)
{
    // Convert each panel into a set of flattened triangles (net)
    std::vector<std::vector<std::array<P2,3>>> panelTris;
    panelTris.reserve(panels.size());
    for (auto &pl : panels)
    {
        std::vector<std::array<P2,3>> tris;
        flattenPanelToNet(sm, pl, tris);
        panelTris.push_back(std::move(tris));
    }
    // Compute hulls for packing (use triangle vertices)
    std::vector<std::pair<std::vector<P2>, std::vector<P2>>> polys; polys.reserve(panelTris.size());
    for (auto &tris : panelTris)
    {
        std::vector<P2> pts;
        for (auto &t : tris)
        {
            pts.push_back(t[0]); pts.push_back(t[1]); pts.push_back(t[2]);
        }
        auto hull = convexHull(pts);
        polys.push_back({pts, hull});
    }
    auto sheets = packPanels(polys, 1000.0, 1000.0, 5.0);
    // produce SVG
    try
    {
        fs::path p(path);
        if (p.has_parent_path()) fs::create_directories(p.parent_path());
        std::ofstream ofs(path);
        if (!ofs.is_open()) return;
        ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
        ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1000\" height=\"1000\">\n";

        // generate a random color per panel
        std::mt19937 rng((unsigned)time(nullptr));
        std::uniform_int_distribution<int> ud(40, 220); // avoid too-dark or too-light
        std::vector<std::array<int,3>> colors(panelTris.size());
        for (size_t i = 0; i < colors.size(); ++i)
        {
            colors[i][0] = ud(rng);
            colors[i][1] = ud(rng);
            colors[i][2] = ud(rng);
        }

        for (auto &sheet : sheets)
        {
            for (auto &pr : sheet)
            {
                int pid = pr.first;
                P2 off = pr.second;
                // write triangles belonging to panel pid
                auto &tris = panelTris[pid];
                auto col = colors[pid % colors.size()];
                for (auto &t : tris)
                {
                    ofs << "<polygon points=\"";
                    for (int k=0;k<3;++k)
                    {
                        double x = t[k].x + off.x + 500.0;
                        double y = -t[k].y + off.y + 500.0;
                        ofs << x << "," << y << " ";
                    }
                    ofs << "\" fill=\"rgb(" << col[0] << "," << col[1] << "," << col[2] << ")\" fill-opacity=\"0.22\" stroke=\"black\" stroke-width=\"0.8\" />\n";
                }
                // removed numbering/labels per request
            }
        }
        ofs << "</svg>\n";
        ofs.close();
    }
    catch (...) { }
}

// Top-level worker invoked when user presses Y: decompose simplified mesh and save SVG
static void decomposeAndNestWorker(SimplMesh sm)
{
    g_decomp_running.store(true);
    g_decomp_progress.store(0);
    // stage 1: panels
    g_decomp_progress.store(10);
    auto panels = decomposeToPanels(sm, 30.0);
    g_decomp_progress.store(50);
    // stage 2: save SVG (simple packing)
    g_decomp_lastOutput.clear();
    std::string out = "outs_simple/panels.svg";
    SavePanelsAsSVG(out, sm, panels);
    g_decomp_lastOutput = out;
    g_decomp_progress.store(100);
    g_decomp_running.store(false);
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
    int targetTriangles = std::max(10, (int)src.faces.size() / 1); // start smaller
    // Editable textbox state for target triangles (user requested an editable field)
    bool targetEditing = false;
    std::string targetBuf = std::to_string(targetTriangles);
    double targetCursorBlink = 0.0;
    bool targetCursorOn = true;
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

        // Press Y to decompose the current simplified mesh into paper-cut panels and pack to SVG
        if (IsKeyPressed(KEY_Y))
        {
            if (!g_decomp_running.load())
            {
                // capture current simplified mesh (make a copy) and run worker
                SimplMesh smcopy = simplified;
                std::thread t(decomposeAndNestWorker, std::move(smcopy));
                t.detach();
            }
            else
            {
                std::cerr << "Decomposition already running.\n";
            }
        }

        // Update camera orbit around center
        camera.position.x = center.x + camRadius * sinf(camYaw) * cosf(camPitch);
        camera.position.y = center.y + camRadius * sinf(camPitch);
        camera.position.z = center.z + camRadius * cosf(camYaw) * cosf(camPitch);
        camera.target = center;

        // Place or move the light with the mouse
        Vector2 mouse = GetMousePosition();
        Ray ray = GetMouseRay(mouse, camera);

        // Textbox rectangle for editing the target triangle count (HUD position)
        Rectangle targetRect = {360, 56, 120, 22};
        bool consumedClick = false;

        // If user clicks the target textbox, enter editing mode and consume the click so it doesn't
        // also place/move the sun.
        if (IsMouseButtonPressed(MOUSE_LEFT_BUTTON))
        {
            if (CheckCollisionPointRec(mouse, targetRect))
            {
                targetEditing = true;
                // Ensure buffer matches current target when entering edit
                targetBuf = std::to_string(targetTriangles);
                consumedClick = true;
            }
            else if (targetEditing)
            {
                // Click outside commits current edit (apply) and allow other handlers to process the click
                if (!targetBuf.empty())
                {
                    try
                    {
                        int val = std::stoi(targetBuf);
                        val = std::max(4, std::min((int)src.faces.size(), val));
                        targetTriangles = val;
                        // kick off recompute immediately
                        recomputeSimpl();
                    }
                    catch (...) { /* ignore parse errors and keep previous target */ }
                }
                targetEditing = false;
            }
        }

        // If we are editing, capture typed characters and special keys
        if (targetEditing)
        {
            // Handle character input (digits only)
            int c = GetCharPressed();
            while (c > 0)
            {
                if ((c >= '0' && c <= '9'))
                {
                    // append digit
                    targetBuf.push_back((char)c);
                }
                c = GetCharPressed();
            }
            // Backspace
            if (IsKeyPressed(KEY_BACKSPACE) && !targetBuf.empty())
                targetBuf.pop_back();
            // Enter -> apply
            if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_KP_ENTER))
            {
                if (!targetBuf.empty())
                {
                    try
                    {
                        int val = std::stoi(targetBuf);
                        val = std::max(4, std::min((int)src.faces.size(), val));
                        targetTriangles = val;
                        recomputeSimpl();
                    }
                    catch (...) {}
                }
                targetEditing = false;
                consumedClick = true; // consume the enter as it was for textbox
            }
            // ESC -> cancel
            if (IsKeyPressed(KEY_ESCAPE))
            {
                targetEditing = false;
            }
        }

        // Only handle sun placement if the left click wasn't consumed by the textbox
        if (IsMouseButtonPressed(MOUSE_LEFT_BUTTON) && !consumedClick)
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
        DrawText(TextFormat("Simplified triangles: %d", (int)simplified.F.size()), 10, 60, 16, DARKGRAY);

    // Draw editable target textbox (click to edit, type digits, Enter to apply)
    // (reuse targetRect declared earlier to avoid redeclaration)
    // background for textbox
        if (targetEditing)
            DrawRectangleRec(targetRect, Fade(SKYBLUE, 0.25f));
        else
            DrawRectangleRec(targetRect, Fade(LIGHTGRAY, 0.25f));
        DrawRectangleLinesEx(targetRect, 1, BLACK);
        const int tfSize = 14;
        const std::string showText = targetEditing ? targetBuf : std::to_string(targetTriangles);
        DrawText(showText.c_str(), (int)targetRect.x + 6, (int)targetRect.y + 3, tfSize, BLACK);
        // caret blink
        if (targetEditing)
        {
            targetCursorBlink += GetFrameTime();
            if (targetCursorBlink >= 0.5)
            {
                targetCursorBlink = 0.0;
                targetCursorOn = !targetCursorOn;
            }
            if (targetCursorOn)
            {
                int tw = MeasureText(showText.c_str(), tfSize);
                DrawText("|", (int)targetRect.x + 6 + tw, (int)targetRect.y + 3, tfSize, BLACK);
            }
        }

        DrawText("Target:", 300, 60, 14, DARKGRAY);
        DrawText("Controls: WASD QE move camera, arrows rotate, mouse wheel zoom", 10, 90, 14, GRAY);
        DrawText("Click target box to edit (digits), Enter to apply; R to re-simplify", 10, 110, 14, GRAY);
        DrawText("Left click = place sun | Ctrl+scroll = move sun depth", 10, 130, 14, ORANGE);
        DrawFPS(screenW - 90, 10);

        // Decomposition / nesting progress HUD
        if (g_decomp_running.load())
        {
            int prog = g_decomp_progress.load();
            int bx = screenW - 300;
            int by = 40;
            DrawRectangle(bx, by, 280, 40, Fade(BLACK, 0.6f));
            DrawText(TextFormat("Decomposing panels... %d%%", prog), bx + 8, by + 8, 14, RAYWHITE);
        }
        else if (!g_decomp_lastOutput.empty())
        {
            DrawText(TextFormat("Last panels saved: %s", g_decomp_lastOutput.c_str()), 10, 150, 14, DARKGRAY);
        }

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
