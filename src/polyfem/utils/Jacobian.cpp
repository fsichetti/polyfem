#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/par_for.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>
#include "Jacobian.hpp"
#include <polyfem/autogen/auto_p_bases.hpp>
#include <polyfem/io/Evaluator.hpp>
#include <polyfem/quadrature/TriQuadrature.hpp>
#include <polyfem/quadrature/TetQuadrature.hpp>

#include <fstream>
#include <map>
#include <set>
#include <sstream>

#ifdef POLYFEM_WITH_MISO
// The checks themselves, posed on miso2 one element at a time; this file maps
// polyfem's meshes, control points and refinement trees onto them.
#include <polyfem/miso2/Validity.hpp>
#endif

using namespace polyfem::assembler;

namespace polyfem::utils
{
	namespace
	{
		int control_point_order(const basis::ElementBases &basis, const basis::ElementBases &gbasis)
		{
			return std::max(basis.bases.front().order(), gbasis.bases.front().order());
		}

		int control_point_order(const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases)
		{
			return control_point_order(bases[0], gbases[0]);
		}

		/// The reference nodes of a simplex of this order, in polyfem's order,
		/// computed once per (dim, order): the checks read them for every
		/// element and every energy evaluation.
		const Eigen::MatrixXd &control_point_nodes(const int dim, const int order)
		{
			static std::mutex mutex;
			static std::map<std::pair<int, int>, Eigen::MatrixXd> cache;
			const std::lock_guard<std::mutex> lock(mutex);
			auto it = cache.find({dim, order});
			if (it == cache.end())
			{
				Eigen::MatrixXd local_pts;
				if (dim == 3)
					autogen::p_nodes_3d(order, local_pts);
				else
					autogen::p_nodes_2d(order, local_pts);
				it = cache.emplace(std::make_pair(dim, order), std::move(local_pts)).first;
			}
			return it->second;
		}

		/// Global node whose displacement each control point copies, or empty
		/// if the displacement basis is not nodal there. @p vals holds the
		/// element's bases evaluated at its @p n_per control points.
		std::vector<int> nodal_nodes(const ElementAssemblyValues &vals, const int n_per)
		{
			// A conforming Lagrange basis of the control-point order is 1 at
			// its own node and 0 at the others (up to the rounding of nodes
			// like 1/3), with a single global of weight 1: each control point
			// is then one entry of u, copied rather than computed.
			constexpr double tol = 1e-10;
			std::vector<int> owner(n_per, -1);
			bool nodal = true;
			for (int j = 0; j < (int)vals.basis_values.size(); ++j)
			{
				const auto &global = vals.basis_values[j].global;
				if (global.size() != 1 || global.front().val != 1)
					nodal = false;
				const Eigen::VectorXd &val = vals.basis_values[j].val;
				for (int k = 0; k < n_per; ++k)
				{
					if (std::abs(val(k) - 1) <= tol)
					{
						nodal = nodal && owner[k] < 0;
						owner[k] = j;
					}
					else if (std::abs(val(k)) > tol)
						nodal = false;
				}
			}
			nodal = nodal && std::find(owner.begin(), owner.end(), -1) == owner.end();
			if (!nodal)
				return {};

			std::vector<int> nodes(n_per);
			for (int k = 0; k < n_per; ++k)
				nodes[k] = vals.basis_values[owner[k]].global.front().index;
			return nodes;
		}

		/// Add the displacement at the control points to @p out, evaluating
		/// the basis there, which rounds: for geometry of higher order than the
		/// displacement, or a non-conforming basis.
		void evaluate_displacement(const ElementAssemblyValues &vals, const Eigen::Ref<const Eigen::VectorXd> &u, const int dim, Eigen::Ref<Eigen::MatrixXd> out)
		{
			for (std::size_t j = 0; j < vals.basis_values.size(); ++j)
				for (const auto &g : vals.basis_values[j].global)
					out += g.val * vals.basis_values[j].val * u.segment(g.index * dim, dim).transpose();
		}
	} // namespace

	Eigen::MatrixXd rest_nodes(const int dim, const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases)
	{
		const Eigen::MatrixXd &local_pts = control_point_nodes(dim, control_point_order(bases, gbases));
		const int n_per = local_pts.rows();
		Eigen::MatrixXd rest(bases.size() * n_per, dim);
		for (int e = 0; e < (int)bases.size(); ++e)
		{
			Eigen::MatrixXd mapped;
			gbases[e].eval_geom_mapping(local_pts, mapped);
			rest.middleRows(e * n_per, n_per) = mapped;
		}
		return rest;
	}

	Eigen::MatrixXd displacement_nodes(const int dim, const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases, const Eigen::VectorXd &u, bool *exact)
	{
		const Eigen::MatrixXd &local_pts = control_point_nodes(dim, control_point_order(bases, gbases));
		const int n_per = local_pts.rows();

		const int n_elem = static_cast<int>(bases.size());

		// Each element writes its own rows, so the elements go in parallel:
		// evaluating the bases at the control points is most of a check's time.
		Eigen::MatrixXd disp = Eigen::MatrixXd::Zero(n_elem * n_per, dim);
		std::vector<char> exact_of(n_elem, 1);
		maybe_parallel_for(n_elem, [&](int start, int end, int /*thread_id*/) {
			for (int e = start; e < end; ++e)
			{
				ElementAssemblyValues vals;
				vals.compute(e, dim == 3, local_pts, bases[e], gbases[e]);

				const std::vector<int> nodes = nodal_nodes(vals, n_per);
				if (!nodes.empty())
				{
					for (int k = 0; k < n_per; ++k)
						disp.row(e * n_per + k) = u.segment(nodes[k] * dim, dim).transpose();
					continue;
				}
				exact_of[e] = 0;
				evaluate_displacement(vals, u, dim, disp.middleRows(e * n_per, n_per));
			}
		});
		if (exact)
			*exact = std::all_of(exact_of.begin(), exact_of.end(), [](const char x) { return x != 0; });
		return disp;
	}

	// The calls below are the ones rest_nodes() and displacement_nodes()
	// make, so the energy sees exactly the numbers the checks certify.
	ElementControlPoints element_control_points(const int dim, const basis::ElementBases &basis, const basis::ElementBases &gbasis)
	{
		ElementControlPoints cp;
		cp.order = control_point_order(basis, gbasis);
		const Eigen::MatrixXd &local_pts = control_point_nodes(dim, cp.order);
		gbasis.eval_geom_mapping(local_pts, cp.rest);

		ElementAssemblyValues vals;
		vals.compute(0, dim == 3, local_pts, basis, gbasis);
		cp.nodes = nodal_nodes(vals, local_pts.rows());
		return cp;
	}

	std::vector<ElementControlPoints> element_control_points(const int dim, const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases)
	{
		std::vector<ElementControlPoints> cps(bases.size());
		maybe_parallel_for(bases.size(), [&](int start, int end, int /*thread_id*/) {
			for (int e = start; e < end; ++e)
				cps[e] = element_control_points(dim, bases[e], gbases[e]);
		});
		return cps;
	}

	Eigen::MatrixXd control_point_displacement(const int dim, const ElementControlPoints &cp, const basis::ElementBases &basis, const basis::ElementBases &gbasis, const Eigen::Ref<const Eigen::VectorXd> &u)
	{
		const int n_per = cp.rest.rows();
		Eigen::MatrixXd disp(n_per, dim);
		if (!cp.nodes.empty())
		{
			for (int k = 0; k < n_per; ++k)
				disp.row(k) = u.segment(cp.nodes[k] * dim, dim).transpose();
			return disp;
		}
		disp.setZero();
		ElementAssemblyValues vals;
		vals.compute(0, dim == 3, control_point_nodes(dim, cp.order), basis, gbasis);
		evaluate_displacement(vals, u, dim, disp);
		return disp;
	}

	Eigen::MatrixXd refined_nodes(const int dim, const int i)
	{
		Eigen::MatrixXd A(dim + 1, dim);
		if (dim == 2)
		{
			A << 0., 0.,
				1., 0.,
				0., 1.;
			switch (i)
			{
			case 0:
				break;
			case 1:
				A.col(0).array() += 1;
				break;
			case 2:
				A.col(1).array() += 1;
				break;
			case 3:
				A.array() -= 1;
				A *= -1;
				break;
			default:
				throw std::runtime_error("Invalid node index");
			}
		}
		else
		{
			A << 0, 0, 0,
				1, 0, 0,
				0, 1, 0,
				0, 0, 1;
			switch (i)
			{
			case 0:
				break;
			case 1:
				A.col(0).array() += 1;
				break;
			case 2:
				A.col(1).array() += 1;
				break;
			case 3:
				A.col(2).array() += 1;
				break;
			case 4:
			{
				Eigen::VectorXd tmp = 1. - A.col(0).array() - A.col(1).array();
				A.col(2) += A.col(1);
				A.col(1) = A.col(0);
				A.col(0) = tmp;
				break;
			}
			case 5:
			{
				Eigen::VectorXd tmp = 1. - A.col(0).array();
				A.col(1) += A.col(0);
				A.col(0) = tmp;
				break;
			}
			case 6:
			{
				Eigen::VectorXd tmp0 = A.col(0);
				Eigen::VectorXd tmp1 = A.col(1);
				A.col(0) = tmp1;
				A.col(1) = 1. - tmp0.array() - tmp1.array();
				A.col(2) += tmp0 + tmp1;
				break;
			}
			case 7:
			{
				Eigen::VectorXd tmp = A.col(1);
				A.col(0) += tmp;
				A.col(1) = 1. - tmp.array();
				A.col(2) += tmp;
				break;
			}
			default:
				throw std::runtime_error("Invalid node index");
			}
		}
		return A / 2;
	}

	Eigen::MatrixXd cone_nodes(const int dim, const int vertex, const int i)
	{
		// Same construction as pymiso's cone_subdivision(): the other vertices,
		// in increasing order, are the corners a, b, c of the facet, and the
		// pieces of its uniform split go to their rows in that order.
		if (dim != 3)
			log_and_throw_error("cone_nodes: only tetrahedra have a cone split, got dim {}", dim);
		if (vertex < 0 || vertex > 3 || i < 0 || i > 3)
			log_and_throw_error("cone_nodes: invalid vertex {} or child {}", vertex, i);
		Eigen::MatrixXd ref(4, 3);
		ref << 0, 0, 0,
			1, 0, 0,
			0, 1, 0,
			0, 0, 1;
		std::vector<int> slots;
		for (int k = 0; k < 4; ++k)
			if (k != vertex)
				slots.push_back(k);
		const Eigen::RowVector3d a = ref.row(slots[0]), b = ref.row(slots[1]), c = ref.row(slots[2]);
		const Eigen::RowVector3d ab = (a + b) / 2, ac = (a + c) / 2, bc = (b + c) / 2;
		const std::array<std::array<Eigen::RowVector3d, 3>, 4> pieces = {{
			{{a, ab, ac}},
			{{ab, b, bc}},
			{{ac, bc, c}},
			{{bc, ac, ab}},
		}};
		Eigen::MatrixXd out(4, 3);
		out.row(vertex) = ref.row(vertex);
		for (int k = 0; k < 3; ++k)
			out.row(slots[k]) = pieces[i][k];
		return out;
	}

	int n_children(const int dim, const int scheme)
	{
		if (subdivision::is_cone(scheme))
			return dim == 3 ? 4 : 2;
		return dim == 3 ? 8 : 4;
	}

	Eigen::MatrixXd child_nodes(const int dim, const int scheme, const int i)
	{
		if (subdivision::is_cone(scheme))
			return cone_nodes(dim, subdivision::cone_vertex(scheme), i);
		return refined_nodes(dim, i);
	}

	namespace
	{
		/// Leaves of @p tree in the simplex @p pts, and for each the sum of
		/// per-level exponents given by @p exponent(scheme).
		template <typename F>
		std::tuple<Eigen::MatrixXd, std::vector<int>> leaves(const Eigen::MatrixXd &pts, const Tree &tree, const F &exponent)
		{
			if (!tree.has_children())
				return {pts, std::vector<int>{0}};

			const int dim = pts.cols();
			Eigen::MatrixXd out;
			std::vector<int> levels;
			for (int i = 0; i < tree.n_children(); i++)
			{
				Eigen::MatrixXd uv;
				uv.setZero(dim + 1, dim + 1);
				uv.rightCols(dim) = child_nodes(dim, tree.scheme(), i);
				if (dim == 2)
					uv.col(0) = 1. - uv.col(2).array() - uv.col(1).array();
				else
					uv.col(0) = 1. - uv.col(3).array() - uv.col(1).array() - uv.col(2).array();

				Eigen::MatrixXd pts_ = uv * pts;

				auto [tmp, L] = leaves(pts_, tree.child(i), exponent);
				if (out.size() == 0)
					out = tmp;
				else
				{
					out.conservativeResize(out.rows() + tmp.rows(), Eigen::NoChange);
					out.bottomRows(tmp.rows()) = tmp;
				}
				const int e = exponent(tree.scheme());
				for (int &l : L)
					l += e;
				levels.insert(levels.end(), L.begin(), L.end());
			}
			return {out, levels};
		}
	} // namespace

	/// @brief given the position of the vertices of a triangle, extract the subtriangle vertices based on the tree
	/// @param pts vertices of the triangle
	/// @param tree refinement hiararchy
	/// @return vertices of the subtriangles, and the refinement level of each subtriangle
	std::tuple<Eigen::MatrixXd, std::vector<int>> extract_subelement(const Eigen::MatrixXd &pts, const Tree &tree)
	{
		return leaves(pts, tree, [](int) { return 1; });
	}

	std::tuple<Eigen::MatrixXd, std::vector<int>> extract_subelement_volumes(const Eigen::MatrixXd &pts, const Tree &tree)
	{
		const int dim = pts.cols();
		return leaves(pts, tree, [dim](int scheme) { return subdivision::is_cone(scheme) ? dim - 1 : dim; });
	}

	std::pair<Eigen::MatrixXd, Eigen::MatrixXd> fatten(const Eigen::MatrixXd &x, const int n)
	{
		constexpr double inf = std::numeric_limits<double>::infinity();
		Eigen::MatrixXd lo = x, hi = x;
		for (Eigen::Index i = 0; i < x.size(); ++i)
			for (int k = 0; k < n; ++k)
			{
				lo(i) = std::nextafter(lo(i), -inf);
				hi(i) = std::nextafter(hi(i), inf);
			}
		return {lo, hi};
	}

	namespace
	{
		/// The affine map from a child of the uniform split back to the
		/// child's own reference coordinates: local = inverse * (x - origin).
		/// The child vertices are multiples of 1/2, so inverse has entries in
		/// {0, +-1, +-2} and the map is exact on dyadic points in double.
		struct ChildFrame
		{
			Eigen::VectorXd origin;
			Eigen::MatrixXd inverse;
		};

		/// The frames of the children of the uniform split in dimension Dim.
		/// Fixed-size matrices: their inverse is the cofactor formula, exact
		/// on these entries (products of halves over a determinant that is a
		/// power of two), where a dynamic-size LU might round.
		template <int Dim>
		std::vector<ChildFrame> compute_child_frames()
		{
			std::vector<ChildFrame> frames;
			for (int i = 0; i < (Dim == 3 ? 8 : 4); ++i)
			{
				const Eigen::MatrixXd V = refined_nodes(Dim, i);
				Eigen::Matrix<double, Dim, Dim> M;
				for (int j = 0; j < Dim; ++j)
					M.col(j) = (V.row(j + 1) - V.row(0)).transpose();
				const Eigen::Matrix<double, Dim, Dim> inverse = M.inverse();
				assert((inverse * M - Eigen::Matrix<double, Dim, Dim>::Identity()).cwiseAbs().maxCoeff() == 0);
				frames.push_back({V.row(0).transpose(), inverse});
			}
			return frames;
		}

		const std::vector<ChildFrame> &child_frames(const int dim)
		{
			static const std::vector<ChildFrame> frames2 = compute_child_frames<2>();
			static const std::vector<ChildFrame> frames3 = compute_child_frames<3>();
			return dim == 3 ? frames3 : frames2;
		}

		/// Number of binary digits after the point of the dyadic x, or
		/// more than 52 if x is not dyadic (then the caller stops there).
		int fractional_bits(double x)
		{
			int bits = 0;
			while (x != std::floor(x) && bits <= 52)
			{
				x *= 2;
				++bits;
			}
			return bits;
		}
	} // namespace

	Tree witness_tree(const int dim, const Eigen::RowVectorXd &point)
	{
		Tree tree;
		if (point.size() != dim || (dim != 2 && dim != 3))
			return tree;
		if ((point.array() < 0).any() || point.sum() > 1)
			return tree;
		int depth = 0;
		for (int k = 0; k < dim; ++k)
			depth = std::max(depth, fractional_bits(point(k)));
		depth = std::min(depth, 52);

		const auto &frames = child_frames(dim);
		Eigen::VectorXd q = point.transpose();
		Tree *node = &tree;
		for (int level = 0; level < depth; ++level)
		{
			int child = -1;
			Eigen::VectorXd local;
			for (int i = 0; i < (int)frames.size() && child < 0; ++i)
			{
				const Eigen::VectorXd lam = frames[i].inverse * (q - frames[i].origin);
				if ((lam.array() >= 0).all() && lam.sum() <= 1)
				{
					child = i;
					local = lam;
				}
			}
			if (child < 0)
				break; // not dyadic after all: the children's rounding let the point slip
			node->add_children((int)frames.size(), subdivision::Uniform);
			node = &node->child(child);
			q = local;
		}
		return tree;
	}

#ifdef POLYFEM_WITH_MISO
	namespace
	{
		static_assert(conservative_default_max_depth == validity::default_max_depth, "one default depth cap");

		/// @brief Report an element type/order the conservative check cannot handle.
		///
		/// The checks cover simplices only: triangles and tetrahedra up to P4.
		/// Anything else (quads, hexahedra, prisms, pyramids, or a higher
		/// order) lands here.
		void check_supported(const int dim, const int order)
		{
			// The checks' unit and this one must free each other's Eigen objects the same way
			// (src/polyfem/miso2/CMakeLists.txt); a mismatch would corrupt the heap silently.
			static const bool same_allocator = validity::checks_use_plain_malloc() == validity::eigen_plain_malloc;
			if (!same_allocator)
				log_and_throw_error("Conservative Jacobian checks: src/polyfem/miso2 and the rest of polyfem see different Eigen allocators (EIGEN_DONT_VECTORIZE / alignment); see src/polyfem/miso2/CMakeLists.txt");
			if (!validity::supported(dim, order))
				log_and_throw_error(
					"Conservative Jacobian check does not support {} of order {}; "
					"supported: triangles and tetrahedra of order 1 to 4. Use "
					"\"check_inversion\": \"Discrete\" for this mesh.",
					dim == 2 ? "2D elements" : "3D elements", order);
		}

		void check_max_depth(const unsigned max_depth)
		{
			if (max_depth > validity::largest_max_depth)
				log_and_throw_error("Conservative Jacobian check: the depth cap {} exceeds {} (solver/advanced/conservative_max_depth)", max_depth, validity::largest_max_depth);
		}

		/// The midpoint of the positive part of an enclosure of det J where the
		/// check passed (the true value is positive), NaN where the enclosure
		/// is certainly non-positive; see robust_evaluate_jacobian().
		double clip(const double lo, const double hi)
		{
			if (!(hi > 0))
				return std::numeric_limits<double>::quiet_NaN();
			const double mid = (std::max(lo, 0.) + hi) / 2;
			return mid > 0 ? mid : hi; // (0 + denorm) / 2 may round to 0
		}
	} // namespace
#endif // POLYFEM_WITH_MISO

	namespace
	{
		/// Local indices, in polyfem's P3 node order, of the element's vertices
		/// and of the control point next to vertex v on the edge to vertex w.
		struct P3Layout
		{
			std::vector<int> vertex;
			std::vector<std::vector<int>> near;
		};

		P3Layout p3_layout(const int dim)
		{
			const Eigen::MatrixXd &x = control_point_nodes(dim, 3);
			const auto find = [&](const Eigen::RowVectorXd &q) {
				for (int i = 0; i < x.rows(); ++i)
					if ((x.row(i) - q).cwiseAbs().maxCoeff() < 1e-12)
						return i;
				log_and_throw_error("P3 node layout: no node at the expected position");
			};
			Eigen::MatrixXd ref = Eigen::MatrixXd::Zero(dim + 1, dim);
			for (int k = 1; k <= dim; ++k)
				ref(k, k - 1) = 1;
			P3Layout layout;
			layout.vertex.resize(dim + 1);
			layout.near.assign(dim + 1, std::vector<int>(dim + 1, -1));
			for (int v = 0; v <= dim; ++v)
			{
				layout.vertex[v] = find(ref.row(v));
				for (int w = 0; w <= dim; ++w)
					if (w != v)
						layout.near[v][w] = find(ref.row(v) + (ref.row(w) - ref.row(v)) / 3.);
			}
			return layout;
		}

		int p3_dim(const std::vector<basis::ElementBases> &bases)
		{
			if (bases.empty())
				log_and_throw_error("Degenerate checks: empty mesh");
			const int n = bases.front().bases.size();
			if (n == 10)
				return 2;
			if (n == 20)
				return 3;
			log_and_throw_error("Degenerate checks require cubic triangles or tetrahedra");
		}

		/// The single global node of local basis @p i, which must have weight 1.
		int unconstrained_node(const basis::ElementBases &bs, const int i)
		{
			const auto &g = bs.bases[i].global();
			if (g.size() != 1 || g[0].val != 1)
				log_and_throw_error("Degenerate checks require unconstrained node numbering");
			return g[0].index;
		}
	} // namespace

	std::vector<DegenerateCorner> read_degenerate_edges(
		const std::string &path,
		const Eigen::VectorXi &input_to_node,
		const std::vector<basis::ElementBases> &bases)
	{
		if (path.empty())
			return {};
		std::ifstream file(path);
		if (!file)
			log_and_throw_error("Cannot read degenerate edges: {}", path);
		std::set<std::pair<int, int>> edges;
		std::string line;
		int number = 0;
		while (std::getline(file, line))
		{
			++number;
			if (line.find_first_not_of(" \t\r") == std::string::npos)
				continue;
			std::istringstream row(line);
			int a, b;
			std::string extra;
			if (!(row >> a >> b) || (row >> extra) || a < 0 || b < 0 || a == b
				|| a >= input_to_node.size() || b >= input_to_node.size())
				log_and_throw_error("Invalid degenerate edge at {}:{}", path, number);
			a = input_to_node[a];
			b = input_to_node[b];
			if (a < 0 || b < 0 || a == b)
				log_and_throw_error("Degenerate edge at {}:{} has no distinct PolyFEM node mapping", path, number);
			edges.emplace(a, b);
		}
		if (edges.empty())
			return {};

		const int dim = p3_dim(bases);
		const int n_per = dim == 3 ? 20 : 10;
		const int max_order = dim == 3 ? 2 : 1;
		const P3Layout layout = p3_layout(dim);

		std::set<std::pair<int, int>> found;
		std::vector<DegenerateCorner> result(bases.size());
		for (size_t e = 0; e < bases.size(); ++e)
		{
			const auto &bs = bases[e];
			if (int(bs.bases.size()) != n_per || bs.bases.front().order() != 3)
				log_and_throw_error("Degenerate edges require uniform cubic simplices");
			for (int v = 0; v <= dim; ++v)
			{
				for (int w = 0; w <= dim; ++w)
				{
					if (v == w)
						continue;
					const auto pair = std::make_pair(unconstrained_node(bs, layout.vertex[v]), unconstrained_node(bs, layout.near[v][w]));
					if (!edges.count(pair))
						continue;
					auto &c = result[e];
					if (c.vertex >= 0 && c.vertex != v)
						log_and_throw_error("Element {}: degenerate corners at more than one vertex are unsupported", e);
					c.vertex = v;
					c.near_nodes.push_back(layout.near[v][w]);
					found.insert(pair);
				}
			}
			if (int(result[e].near_nodes.size()) > max_order)
				log_and_throw_error("Element {}: {} collapsed control points at one corner; at most {} supported in {}D",
									e, result[e].near_nodes.size(), max_order, dim);
		}
		if (found != edges)
			log_and_throw_error("A degenerate edge is not a corner-to-adjacent-control-point edge of a cubic element");
		return result;
	}

#ifdef POLYFEM_WITH_MISO
	namespace
	{
		/// Whether @p basis is Bernstein (true) or Lagrange (false) of order p.
		bool is_bernstein(const basis::ElementBases &basis, const int dim, const int p)
		{
			const Eigen::MatrixXd &x = control_point_nodes(dim, p);
			std::vector<assembler::AssemblyValues> values;
			basis.evaluate_bases(x, values);
			bool bernstein = true, lagrange = true;
			for (int i = 0; i < x.rows(); ++i)
			{
				Eigen::MatrixXd expected;
				if (dim == 3)
					autogen::p_basis_value_3d(true, p, i, x, expected);
				else
					autogen::p_basis_value_2d(true, p, i, x, expected);
				bernstein = bernstein && values[i].val.isApprox(expected, 1e-12);
				Eigen::MatrixXd unit = Eigen::MatrixXd::Zero(x.rows(), 1);
				unit(i, 0) = 1;
				lagrange = lagrange && values[i].val.isApprox(unit, 1e-12);
			}
			if (!bernstein && !lagrange)
				log_and_throw_error("Unsupported basis in the degenerate Jacobian check: neither Bernstein nor Lagrange");
			return bernstein;
		}

		/// Enclosures of the Bernstein coefficients of order 3 of the geometry
		/// of one element: its coefficients (Lagrange values or Bernstein
		/// coefficients, each a sum of weighted nodes, enclosed), converted
		/// and degree-elevated by miso2 in interval arithmetic.
		std::pair<Eigen::MatrixXd, Eigen::MatrixXd> rest_bernstein_enclosure(const basis::ElementBases &gbs, const int dim)
		{
			const int q = gbs.bases.front().order();
			if (q > 3)
				log_and_throw_error("Degenerate checks: geometry of order {} > 3", q);
			const Eigen::MatrixXd &nodes = control_point_nodes(dim, q);
			if (nodes.rows() != (Eigen::Index)gbs.bases.size())
				log_and_throw_error("Degenerate checks require simplex geometry");
			Eigen::MatrixXd lo(nodes.rows(), dim), hi(nodes.rows(), dim);
			for (Eigen::Index i = 0; i < nodes.rows(); ++i)
			{
				const auto &globals = gbs.bases[i].global();
				for (int d = 0; d < dim; ++d)
				{
					// sum of val * node over the globals: exact for one node of
					// weight 1, otherwise k roundings of products and sums, each
					// at most half an ulp of a partial result bounded by the
					// sum of the terms' magnitudes
					double s = 0, magnitude = 0;
					for (const auto &g : globals)
					{
						s += g.val * g.node[d];
						magnitude += std::abs(g.val * g.node[d]);
					}
					if (globals.size() == 1 && globals.front().val == 1)
						lo(i, d) = hi(i, d) = globals.front().node[d];
					else
					{
						const double width = std::nextafter(2 * globals.size() * std::numeric_limits<double>::epsilon() * magnitude, std::numeric_limits<double>::infinity()) + std::numeric_limits<double>::denorm_min();
						lo(i, d) = s - width;
						hi(i, d) = s + width;
					}
				}
			}
			return validity::cubic_bernstein_enclosure(dim, q, is_bernstein(gbs, dim, q), nodes, control_point_nodes(dim, 3), lo, hi);
		}
	} // namespace
#endif

	DegenerateMesh make_degenerate_mesh(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		std::vector<DegenerateCorner> corners)
	{
		DegenerateMesh m;
#ifdef POLYFEM_WITH_MISO
		if (p3_dim(bases) != dim)
			log_and_throw_error("Degenerate checks: {}D mesh with elements of another dimension", dim);
		m.dim = dim;
		m.n_per = dim == 3 ? 20 : 10;
		if (corners.empty())
			corners.resize(bases.size());
		if (corners.size() != bases.size())
			log_and_throw_error("Degenerate checks: {} corner entries for {} elements", corners.size(), bases.size());
		m.corners = std::move(corners);
		m.rest_lo.resize(bases.size() * m.n_per, dim);
		m.rest_hi.resize(bases.size() * m.n_per, dim);
		m.dofs.resize(bases.size() * m.n_per);

		for (size_t e = 0; e < bases.size(); ++e)
		{
			const auto &bs = bases[e];
			if (int(bs.bases.size()) != m.n_per || bs.bases.front().order() != 3 || !is_bernstein(bs, dim, 3))
				log_and_throw_error("Degenerate checks require a cubic Bernstein displacement (element {})", e);
			for (int i = 0; i < m.n_per; ++i)
				m.dofs[e * m.n_per + i] = unconstrained_node(bs, i);
			const auto [lo, hi] = rest_bernstein_enclosure(gbases[e], dim);
			m.rest_lo.middleRows(e * m.n_per, m.n_per) = lo;
			m.rest_hi.middleRows(e * m.n_per, m.n_per) = hi;
			// Trusted declarations assert exact equality of these Bernstein
			// coefficients. Use one enclosure for the shared geometric value;
			// independent Lagrange conversions need not produce equal bounds.
			const auto &corner = m.corners[e];
			if (corner.vertex >= 0)
				for (const int near : corner.near_nodes)
				{
					m.rest_lo.row(e * m.n_per + near) = m.rest_lo.row(e * m.n_per + corner.vertex);
					m.rest_hi.row(e * m.n_per + near) = m.rest_hi.row(e * m.n_per + corner.vertex);
				}
		}
#else
		log_and_throw_error("Enable the Miso library to allow the degenerate Jacobian check!");
#endif
		return m;
	}

	quadrature::Quadrature degenerate_quadrature(const int dim)
	{
		quadrature::Quadrature quad;
		if (dim == 2)
			quadrature::TriQuadrature(false).get_quadrature(degenerate_quadrature_order, quad);
		else
			quadrature::TetQuadrature(false).get_quadrature(degenerate_quadrature_order, quad);
		if (quad.weights.size() == 0 || quad.weights.minCoeff() <= 0)
			log_and_throw_error("The degenerate checks' quadrature rule of order {} has non-positive weights", degenerate_quadrature_order);
		return quad;
	}

	ElementControlPoints degenerate_control_points(const DegenerateMesh &m, const int e)
	{
		ElementControlPoints cp;
		cp.order = 3;
		cp.bernstein = true;
		cp.rest = m.rest_lo.middleRows(e * m.n_per, m.n_per);
		cp.rest_hi = m.rest_hi.middleRows(e * m.n_per, m.n_per);
		cp.nodes.assign(m.dofs.begin() + e * m.n_per, m.dofs.begin() + (e + 1) * m.n_per);
		return cp;
	}

	Eigen::VectorXd robust_evaluate_jacobian_bernstein(
		const Eigen::MatrixXd &rest_lo,
		const Eigen::MatrixXd &rest_hi,
		const Eigen::MatrixXd &disp,
		const Eigen::MatrixXd &uv)
	{
		Eigen::VectorXd result(uv.rows());
#ifdef POLYFEM_WITH_MISO
		const int dim = rest_lo.cols();
		const auto [lo, hi] = validity::evaluate_jacobian_bernstein(dim, control_point_nodes(dim, 3), rest_lo, rest_hi, disp, uv);
		for (Eigen::Index k = 0; k < uv.rows(); ++k)
			result(k) = clip(lo(k), hi(k));
#else
		log_and_throw_error("Enable the Miso library to allow robust Jacobian evaluation!");
#endif
		return result;
	}


	Eigen::VectorXd robust_evaluate_jacobian(
		const int order,
		const Eigen::MatrixXd &rest,
		const Eigen::MatrixXd &disp,
		const Eigen::MatrixXd &uv)
	{
		Eigen::VectorXd result(uv.rows());
#ifdef POLYFEM_WITH_MISO
		const int dim = rest.cols();
		check_supported(dim, order);
		// Where the check passed, the true value is positive: keep the part
		// of the interval above zero and take its midpoint (clip).
		const auto [lo, hi] = validity::evaluate_jacobian(dim, order, control_point_nodes(dim, order), rest, disp, uv);
		for (Eigen::Index k = 0; k < uv.rows(); ++k)
			result(k) = clip(lo(k), hi(k));
#else
		log_and_throw_error("Enable the Miso library to allow robust Jacobian evaluation!");
#endif
		return result;
	}

#ifdef POLYFEM_WITH_MISO
	namespace
	{
		/// The static check of every element of configuration @p u, in parallel
		/// (each element is an independent search).
		std::vector<validity::StaticResult> static_checks(
			const int dim,
			const std::vector<basis::ElementBases> &bases,
			const std::vector<basis::ElementBases> &gbases,
			const Eigen::VectorXd &u,
			const double threshold,
			const unsigned max_depth,
			const Eigen::MatrixXd *rest)
		{
			const int order = control_point_order(bases, gbases);
			check_supported(dim, order);
			check_max_depth(max_depth);
			const Eigen::MatrixXd &local_pts = control_point_nodes(dim, order);
			const int n_per = local_pts.rows();
			const int n_elem = static_cast<int>(bases.size());
			// Rest and displacement go to the checks separately, so a rest
			// computed here matches the cached one.
			const Eigen::MatrixXd rest_here = rest ? Eigen::MatrixXd() : rest_nodes(dim, bases, gbases);
			const Eigen::MatrixXd &r = rest ? *rest : rest_here;
			const Eigen::MatrixXd d = displacement_nodes(dim, bases, gbases, u);

			std::vector<validity::StaticResult> results(n_elem);
			maybe_parallel_for(n_elem, [&](int start, int end, int /*thread_id*/) {
				for (int e = start; e < end; ++e)
					results[e] = validity::static_check(
						dim, order, local_pts, r.middleRows(e * n_per, n_per), d.middleRows(e * n_per, n_per), threshold, max_depth);
			});
			return results;
		}

		/// The DegenerateMesh @p m checked against the mesh (@p n_bases and
		/// @p n_gbases elements, 0 when not given) and the dofs of @p u before
		/// any check runs on it, so that a malformed mesh is refused before any
		/// rounding region is entered.
		void check_degenerate_mesh(const DegenerateMesh &m, const int dim, const size_t n_bases, const size_t n_gbases, const Eigen::VectorXd &u, const double threshold, const unsigned max_depth)
		{
			check_supported(dim, 3);
			check_max_depth(max_depth);
			if (m.dim != dim || m.n_per != (dim == 3 ? 20 : 10))
				log_and_throw_error("Degenerate checks: the DegenerateMesh is not a cubic {}D mesh", dim);
			const size_t n = m.corners.size();
			const Eigen::Index rows = static_cast<Eigen::Index>(n * m.n_per);
			if ((n_bases != 0 && n_bases != n) || (n_gbases != 0 && n_gbases != n))
				log_and_throw_error("Degenerate checks: a DegenerateMesh of {} elements for a mesh of {}", n, n_bases != 0 ? n_bases : n_gbases);
			if (m.rest_lo.rows() != rows || m.rest_hi.rows() != rows || m.rest_lo.cols() != dim || m.rest_hi.cols() != dim || m.dofs.size() != static_cast<size_t>(rows))
				log_and_throw_error("Degenerate checks: the DegenerateMesh does not describe {} elements of {} control points", n, m.n_per);
			for (const int dof : m.dofs)
				if (dof < 0 || static_cast<Eigen::Index>(dof + 1) * dim > u.size())
					log_and_throw_error("Degenerate checks: displacement dof {} outside a vector of {} entries", dof, u.size());
			// A marked corner is a vertex of the simplex (local nodes 0 to dim)
			// with at most dim collapsed control points, each the edge control
			// point next to it (at v + (w - v) / 3 for another vertex w): with k
			// of them, J at the corner has rank at most dim - k and det J
			// vanishes there to order k, the known zero declared to miso2.
			const Eigen::MatrixXd &nodes = control_point_nodes(dim, 3);
			for (size_t e = 0; e < n; ++e)
			{
				const auto &c = m.corners[e];
				if (c.vertex < 0)
					continue;
				if (c.vertex > dim || c.near_nodes.size() > static_cast<size_t>(dim))
					log_and_throw_error("Element {}: degenerate corner at local node {} with {} collapsed control points", e, c.vertex, c.near_nodes.size());
				for (const int near : c.near_nodes)
				{
					if (near < 0 || near >= m.n_per || near == c.vertex || std::count(c.near_nodes.begin(), c.near_nodes.end(), near) != 1)
						log_and_throw_error("Element {}: collapsed control point {} is not a distinct local node", e, near);
					const Eigen::RowVectorXd w = 3 * nodes.row(near) - 2 * nodes.row(c.vertex);
					bool adjacent = false;
					for (int v = 0; v <= dim; ++v)
						adjacent = adjacent || (w - nodes.row(v)).cwiseAbs().maxCoeff() < 1e-12;
					if (!adjacent)
						log_and_throw_error("Element {}: collapsed control point {} is not next to vertex {} on an edge", e, near, c.vertex);
				}
			}
			// A marked leaf is compared with 0 (miso2's degenerateAt), and at a
			// collapsed corner det J is 0, so no other threshold can hold there.
			if (threshold != 0)
				log_and_throw_error("Degenerate checks compare det J with 0, not with the threshold {}: det J vanishes at a collapsed corner", threshold);
		}

		/// Displacement of every control point of @p m: row e * n_per + i is
		/// dof dofs[e * n_per + i] of @p u, read as is.
		Eigen::MatrixXd degenerate_displacement(const DegenerateMesh &m, const Eigen::VectorXd &u)
		{
			Eigen::MatrixXd d(m.dofs.size(), m.dim);
			for (size_t k = 0; k < m.dofs.size(); ++k)
				d.row(k) = u.segment(m.dofs[k] * m.dim, m.dim).transpose();
			return d;
		}

		/// The collapse of every marked corner of @p m must hold in the
		/// displacement @p d: each collapsed control point has the displacement
		/// of its corner, entry by entry (the rest enclosures are already one,
		/// make_degenerate_mesh), so that det J's known zero there is exact.
		void require_collapse(const DegenerateMesh &m, const Eigen::MatrixXd &d)
		{
			for (size_t e = 0; e < m.corners.size(); ++e)
			{
				const auto &c = m.corners[e];
				if (c.vertex < 0)
					continue;
				for (const int near : c.near_nodes)
					if (!(d.row(e * m.n_per + near).array() == d.row(e * m.n_per + c.vertex).array()).all())
						log_and_throw_error("Element {}: the control point {} collapsed onto local vertex {} does not move with it", e, near, c.vertex);
			}
		}

		/// The static check of every element of a DegenerateMesh in configuration
		/// @p u, in parallel: the Bernstein control points, det J compared with 0,
		/// the known zero of a marked corner declared to the search.
		std::vector<validity::StaticResult> degenerate_static_checks(
			const DegenerateMesh &m,
			const int dim,
			const size_t n_bases,
			const size_t n_gbases,
			const Eigen::VectorXd &u,
			const double threshold,
			const unsigned max_depth)
		{
			check_degenerate_mesh(m, dim, n_bases, n_gbases, u, threshold, max_depth);
			const Eigen::MatrixXd d = degenerate_displacement(m, u);
			require_collapse(m, d);
			const Eigen::MatrixXd &local_pts = control_point_nodes(dim, 3);
			const int n_per = m.n_per;
			const int n_elem = static_cast<int>(m.corners.size());
			std::vector<validity::StaticResult> results(n_elem);
			maybe_parallel_for(n_elem, [&](int start, int end, int /*thread_id*/) {
				for (int e = start; e < end; ++e)
				{
					const DegenerateCorner &c = m.corners[e];
					results[e] = validity::static_check_bernstein(
						dim, local_pts, m.rest_lo.middleRows(e * n_per, n_per), m.rest_hi.middleRows(e * n_per, n_per), d.middleRows(e * n_per, n_per),
						c.vertex, static_cast<unsigned>(c.near_nodes.size()), max_depth);
				}
			});
			return results;
		}

		/// The continuous check of every element of a DegenerateMesh over the
		/// step @p u1 -> @p u2 (widened as in max_time_step), in parallel.
		std::vector<validity::ContinuousResult> degenerate_continuous_checks(
			const DegenerateMesh &m,
			const int dim,
			const size_t n_bases,
			const size_t n_gbases,
			const Eigen::VectorXd &u1,
			const Eigen::VectorXd &u2,
			const double precision,
			const double threshold,
			const unsigned max_depth,
			const unsigned max_iter)
		{
			check_degenerate_mesh(m, dim, n_bases, n_gbases, u1, threshold, max_depth);
			if (u2.size() != u1.size())
				log_and_throw_error("Degenerate checks: the step's endpoints have {} and {} entries", u1.size(), u2.size());
			const Eigen::MatrixXd d1_pt = degenerate_displacement(m, u1);
			const Eigen::MatrixXd d2_pt = degenerate_displacement(m, u2);
			require_collapse(m, d1_pt);
			require_collapse(m, d2_pt);
			const auto [d1_lo, d1_hi] = fatten(d1_pt, 1);
			const auto [d2_lo, d2_hi] = fatten(d2_pt, 2);
			const Eigen::MatrixXd &local_pts = control_point_nodes(dim, 3);
			const int n_per = m.n_per;
			const int n_elem = static_cast<int>(m.corners.size());
			std::vector<validity::ContinuousResult> results(n_elem);
			maybe_parallel_for(n_elem, [&](int start, int end, int /*thread_id*/) {
				for (int e = start; e < end; ++e)
				{
					const auto rows = [&](const Eigen::MatrixXd &x) { return Eigen::MatrixXd(x.middleRows(e * n_per, n_per)); };
					const DegenerateCorner &c = m.corners[e];
					results[e] = validity::continuous_check_bernstein(
						dim, local_pts, rows(m.rest_lo), rows(m.rest_hi), rows(d1_lo), rows(d1_hi), rows(d2_lo), rows(d2_hi),
						c.vertex, static_cast<unsigned>(c.near_nodes.size()), precision, max_depth, max_iter);
				}
			});
			return results;
		}
	} // namespace
#endif

	// Debug utility: counts elements with invalid Jacobian in a given configuration.
	// Not used in the solve loop; called for diagnostics and visualization.
	std::vector<int> count_invalid(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u,
		const unsigned max_depth,
		const Eigen::MatrixXd *rest,
		const DegenerateMesh *degenerate)
	{
		std::vector<int> invalidList;
#ifdef POLYFEM_WITH_MISO
		const auto results = degenerate && !degenerate->empty()
								 ? degenerate_static_checks(*degenerate, dim, bases.size(), gbases.size(), u, 0., max_depth)
								 : static_checks(dim, bases, gbases, u, 0., max_depth, rest);
		int gave_up = 0;
		for (int e = 0; e < (int)results.size(); ++e)
		{
			if (results[e].invalid)
				invalidList.push_back(e);
			gave_up += results[e].gave_up;
		}
		if (gave_up > 0)
			logger().warn("Jacobian check gave up on {} elements at the depth cap {} or the memory cap; they count as invalid", gave_up, max_depth);
#else
		log_and_throw_error("Enable Bezier or Miso library to allow robust Jacobian check!");
#endif
		return invalidList;
	}

	std::tuple<bool, int, Tree>
	is_valid(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u,
		const double threshold,
		const unsigned max_depth,
		const Eigen::MatrixXd *rest,
		const DegenerateMesh *degenerate)
	{
#ifdef POLYFEM_WITH_MISO
		const auto results = degenerate && !degenerate->empty()
								 ? degenerate_static_checks(*degenerate, dim, bases.size(), gbases.size(), u, threshold, max_depth)
								 : static_checks(dim, bases, gbases, u, threshold, max_depth, rest);
		for (int e = 0; e < (int)results.size(); ++e)
		{
			if (!results[e].invalid)
				continue;
			if (results[e].gave_up)
				logger().warn("Jacobian check gave up at element {} at the depth cap {} or the memory cap; witness: the deepest undecided box", e, max_depth);
			// The tree is the path to the certified point. P1 has a constant
			// Jacobian and no witness, and a violation at a corner is already
			// sampled by the corner quadrature (the degenerate checks never
			// certify one at a collapsed corner): the tree stays empty.
			return {false, e, witness_tree(dim, results[e].witness)};
		}
		return {true, -1, Tree{}};
#else
		log_and_throw_error("Enable Bezier or Miso library to allow robust Jacobian check!");
		return {false, -1, Tree{}};
#endif
	}

	std::pair<StaticJacobianStatus, Tree> check_cubic_tet_static(
		const Eigen::MatrixXd &rest, const Eigen::MatrixXd &displacement,
		const double threshold, const unsigned /*max_iter*/)
	{
#ifdef POLYFEM_WITH_MISO
		if (rest.rows() != 20 || rest.cols() != 3 || displacement.rows() != 20 || displacement.cols() != 3)
			log_and_throw_error("check_cubic_tet_static: 20 x 3 rest and displacement matrices expected, got {} x {} and {} x {}", rest.rows(), rest.cols(), displacement.rows(), displacement.cols());
		const validity::StaticResult result = validity::static_check(
			3, 3, control_point_nodes(3, 3), rest, displacement, threshold, conservative_default_max_depth);
		const StaticJacobianStatus status = result.gave_up ? StaticJacobianStatus::Inconclusive
											: result.invalid ? StaticJacobianStatus::Invalid
															 : StaticJacobianStatus::Valid;
		return {status, witness_tree(3, result.witness)};
#else
		log_and_throw_error("Enable the Miso library to allow the cubic tetrahedron static check!");
#endif
	}

	std::tuple<double, int, double, Tree> max_time_step(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u1,
		const Eigen::VectorXd &u2,
		double precision,
		double threshold,
		const unsigned max_depth,
		const unsigned max_iter,
		const Eigen::MatrixXd *rest,
		const DegenerateMesh *degenerate)
	{
#ifdef POLYFEM_WITH_MISO
		const bool marked = degenerate && !degenerate->empty();
		const int order = marked ? 3 : control_point_order(bases, gbases);
		std::vector<validity::ContinuousResult> results;
		if (marked)
			results = degenerate_continuous_checks(*degenerate, dim, bases.size(), gbases.size(), u1, u2, precision, threshold, max_depth, max_iter);
		else
		{
			check_supported(dim, order);
			check_max_depth(max_depth);
			const Eigen::MatrixXd &local_pts = control_point_nodes(dim, order);
			const int n_per = local_pts.rows();
			const int n_elem = static_cast<int>(bases.size());
			// As in is_valid(): rest and displacement separately.
			const Eigen::MatrixXd rest_here = rest ? Eigen::MatrixXd() : rest_nodes(dim, bases, gbases);
			const Eigen::MatrixXd &r = rest ? *rest : rest_here;
			bool exact = true;
			const Eigen::MatrixXd d1_pt = displacement_nodes(dim, bases, gbases, u1, &exact);
			const Eigen::MatrixXd d2_pt = displacement_nodes(dim, bases, gbases, u2);
			if (!exact)
			{
				static std::once_flag warned;
				std::call_once(warned, [] {
					logger().warn("Continuous Jacobian check: the displacement is evaluated at the control points rather than "
								  "read from the solver's vector (geometry of higher order than the displacement, or a "
								  "non-conforming basis), so the certificate does not strictly cover the rounding of the step");
				});
			}

			// Erratum (hocgv-miso fix.pdf), steps 2-3, on the solver's own vector:
			// u2 = u1 + T dx was computed with one rounding (step_along in
			// polysolve), so one representable value on each side contains the
			// exact endpoint, and one more on both endpoints covers any correctly
			// rounded point in between, which is what the solver takes once the
			// step is capped. The rest positions are exact data for the problem.
			const auto [d1_lo, d1_hi] = fatten(d1_pt, 1);
			const auto [d2_lo, d2_hi] = fatten(d2_pt, 2);

			results.resize(n_elem);
			maybe_parallel_for(n_elem, [&](int start, int end, int /*thread_id*/) {
				for (int e = start; e < end; ++e)
				{
					const auto rows = [&](const Eigen::MatrixXd &m) { return Eigen::MatrixXd(m.middleRows(e * n_per, n_per)); };
					results[e] = validity::continuous_check(
						dim, order, local_pts, rows(r), rows(d1_lo), rows(d1_hi), rows(d2_lo), rows(d2_hi),
						threshold, precision, max_depth, max_iter);
				}
			});
		}
		const int n_elem = static_cast<int>(results.size());

		double step = 1.0;
		int invalid_id = -1;
		double invalid_step = 1.0;
		Tree tree;
		int gave_up = 0, stopped = 0, iteration_capped = 0;
		for (int e = 0; e < n_elem; ++e)
		{
			const auto &res = results[e];
			if (res.unresolved)
			{
				++gave_up;
				stopped += res.lower <= 0;
				iteration_capped += res.iteration_cap;
			}
			if (res.lower < step)
			{
				step = res.lower;
				invalid_id = e;
				invalid_step = res.upper;
				// P1 is a problem in t only: its witness carries no spatial
				// location to refine towards.
				tree = order > 1 ? witness_tree(dim, res.witness) : Tree{};
			}
		}
		if (stopped > 0)
			logger().error("Continuous Jacobian check gave up with step size 0 on {} elements ({} at the iteration cap {}, the rest at the depth cap {} or the memory cap)", stopped, iteration_capped, max_iter, max_depth);
		else if (gave_up > 0)
			logger().warn("Continuous Jacobian check gave up on {} elements ({} at the iteration cap {}, the rest at the depth cap {} or the memory cap); the step {} is still certified", gave_up, iteration_capped, max_iter, max_depth, step);

		return {step, invalid_id, invalid_step, tree};
#else
		log_and_throw_error("Enable Bezier or Miso library to allow robust Jacobian check!");
		return {1.0, -1, 1.0, Tree{}};
#endif
	}
} // namespace polyfem::utils
