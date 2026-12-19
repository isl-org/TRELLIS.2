# Citations & Algorithmic Sources for Open3D `t::geometry::TriangleMesh` Mesh Processing Methods

*Verified primary and original publications for algorithmic components.*

## 1. `SimplifyQuadricDecimation` (Parallel Non-Manifold Regularized QEM)
- **Quadric Error Metrics (QEM):** Garland & Heckbert (1997), *"Surface Simplification Using Quadric Error Metrics"*, *Proceedings of the 24th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '97)*, pp. 209–216, DOI: `10.1145/258734.258849`.
- **Link-Condition Topological Guard:** Dey, Edelsbrunner, Guha & Nekhayev (1999), *"Topology Preserving Edge Contraction"*, *Publications de l'Institut Mathématique*, 66(80):23–45 (building on the edge-collapse mesh optimization framework of Hoppe, DeRose, Duchamp, McDonald & Stuetzle, *"Mesh Optimization"*, *SIGGRAPH '93*).
- **Equilateral Shape Metric $\mu$ (`1 - mu` skinny penalty):** Lo (1989), *"Generating Quadrilateral Elements on Plane and over Curved Surfaces"*, *Computers & Structures*, 31(3):421–426, DOI: `10.1016/0045-7949(89)90017-9` (also used in Bank's PLTMG `TRIGEN`; see Pébay & Baker, 2003, *"Analysis of Triangle Quality Measures"*, *Mathematics of Computation*, 72(244):1817–1839, DOI: `10.1090/S0025-5718-03-01509-2`, for comparative analysis).
- **Parallel Independent-Set Batching (`atomicMin` matching) & Regularization:** Adapted from **CuMesh** (`CuMesh/src/simplify.cu`, `microsoft/TRELLIS.2`; Xiang, Chen, Xu, Wang, Lv, Deng, Zhu, Dong, Zhao, Yuan & Yang, 2025, *"TRELLIS.2: Native and Compact Structured Latents for 3D Generation"*, `arXiv:2512.14692`), combined with parallel MIS and prefix-scan primitives from Luby (1985/1986), *"A Simple Parallel Algorithm for the Maximal Independent Set Problem"* (*STOC '85*, pp. 1–10, DOI: `10.1145/22145.22146`; *SIAM Journal on Computing*, 15(4):1036–1053, 1986, DOI: `10.1137/0215074`) and Blelloch (1990), *"Prefix Sums and Their Applications"* (CMU-CS-90-190).

## 2. `ComputeCharts` (Normal-Cone Graph Contraction)
- **Normal-Cone Bounding & Face-Cluster Contraction:** Garland, Willmott & Heckbert (2001), *"Hierarchical Face Clustering on Polygonal Surfaces"*, *Proceedings of the 2001 Symposium on Interactive 3D Graphics (I3D '01)*, pp. 49–58; Sander, Wood, Gortler, Snyder & Hoppe (2003), *"Multi-Chart Geometry Images"*, *Proceedings of the Eurographics/ACM SIGGRAPH Symposium on Geometry Processing (SGP '03)*, pp. 146–155 (see also Sander, Snyder, Gortler & Hoppe, 2001, *"Texture Mapping Progressive Meshes"*, *SIGGRAPH '01*, for planarity/compactness chart partitioning).
- **Parallel Independent-Set Chart Contraction:** Ported from **CuMesh** (`CuMesh/src/atlas.cu`, `compute_charts`, Xiang et al., 2025, `arXiv:2512.14692`).

## 3. `ComputeUVAtlas` (Chart-Bucketed Partitioning + Global Packing)
- **Iso-Chart UV Partitioning & Packing:** Zhou, Snyder, Guo & Shum (2004), *"Iso-charts: Stretch-driven Mesh Parameterization using Spectral Analysis"*, *Proceedings of the 2004 Eurographics/ACM SIGGRAPH Symposium on Geometry Processing (SGP '04)*, pp. 45–54, DOI: `10.1145/1057432.1057439`; Microsoft **UVAtlas** (`microsoft/UVAtlas`, `UVAtlasPartition` + `UVAtlasPack`).
- **Whole-Chart Load-Balanced Bucketing (LPT):** Graham (1969), *"Bounds on Multiprocessing Timing Anomalies"*, *SIAM Journal on Applied Mathematics*, 17(2):416–429, DOI: `10.1137/0117039`.

## 4. `RepairNonManifoldEdges` & `RemoveSmallConnectedComponents` (Hook-and-Compress Union-Find)
- **Lock-Free Parallel Union-Find (Hook-and-Compress):** Shiloach & Vishkin (1982), *"An $O(\log n)$ Parallel Connectivity Algorithm"*, *Journal of Algorithms*, 3(1):57–67, DOI: `10.1016/0196-6774(82)90008-6`; Jayanti & Tarjan (2016), *"A Randomized Concurrent Algorithm for Disjoint Set Union"*, *Proceedings of the 2016 ACM Symposium on Principles of Distributed Computing (PODC '16)*, pp. 75–82 (`arXiv:1612.01514`, DOI: `10.48550/arXiv.1612.01514`).
- **Non-Destructive Face-Corner Manifold Splitting:** Ported from **CuMesh** (`CuMesh/src/clean_up.cu`, `repair_non_manifold_edges`, Xiang et al., 2025, `arXiv:2512.14692`).

## 5. `OrientTriangles` (Signed Parity Propagation + Outward Orientation)
- **Signed Hook-and-Compress Manifold Parity:** Extension of Shiloach & Vishkin (1982) with 1-bit parity packing, ported from **CuMesh** (`CuMesh/src/clean_up.cu`, `unify_face_orientations`, Xiang et al., 2025, `arXiv:2512.14692`), combined with closed-shell signed volume and BVH reference-normal voting for open shells.

## 6. `ComputeVertexNormals(..., crease_angle_deg)` (Crease-Angle Normal Splitting)
- **Interior-Angle-Weighted Vertex Normals:** Thürmer & Wüthrich (1998), *"Computing Vertex Normals from Polygonal Facets"*, *Journal of Graphics Tools*, 3(1):43–46, DOI: `10.1080/10867651.1998.10487487`.
- **Piecewise-Smooth Crease Splitting:** Hoppe, DeRose, Duchamp, McDonald & Stuetzle (1994), *"Piecewise Smooth Surface Reconstruction"*, *Proceedings of the 21st Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '94)*, pp. 295–302, DOI: `10.1145/192161.192286`.

## 7. `RemoveDuplicatedTriangles` & Flat CSR Primitives
- **SplitMix64 Hashing:** Steele, Lea & Flood (2014), *"Fast Splittable Pseudorandom Number Generators"*, *Proceedings of the 2014 ACM International Conference on Object Oriented Programming Systems Languages & Applications (OOPSLA '14)*, pp. 453–472, DOI: `10.1145/2660193.2660195`.
- **Sort-Scan CSR Construction:** Blelloch (1990), *"Prefix Sums and Their Applications"* (CMU-CS-90-190); Merrill & Grimshaw (2010), *"Revisiting Sorting for GPGPU Stream Architectures"*, *PACT '10*, pp. 545–546, DOI: `10.1145/1854273.1854344`, and Merrill & Grimshaw (2011), *"High Performance and Scalable Radix Sorting: A Case Study of Implementing Dynamic Parallelism for GPU Computing"*, *Parallel Processing Letters*, 21(2):245–272, DOI: `10.1142/S0129626411000187`.
