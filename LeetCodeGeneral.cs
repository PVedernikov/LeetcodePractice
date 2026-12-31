namespace LeetcodePreapare;

public class LeetCodeGeneral
{
    // 24. Swap Nodes in Pairs
    // Given a linked list, swap every two adjacent nodes and return its head.
    // You must solve the problem without modifying the values in the list's nodes (i.e., only nodes themselves may be changed.)
    // Example 1:
    // Input:  [1,2,3,4]
    // Output: [2,1,4,3]
    // Linked List
    #region 24. Swap Nodes in Pairs
    public ListNode SwapPairs(ListNode head)
    {
        if (head is null || head.next is null) return head;
        ListNode prev = null;
        var first = head;
        var result = head.next;
        while (first is not null)
        {
            var second = first.next;
            if (second is not null)
            {
                first.next = second.next;
                second.next = first;
                if (prev is not null)
                {
                    prev.next = second;
                }
                prev = first;
            }
            first = first.next;
        }
        return result;
    }
    #endregion


    // 28. Find the Index of the First Occurrence in a String
    // Given two strings needle and haystack, return the index of the first occurrence of needle in haystack, or -1 if needle is not part of haystack.
    // TODO: implement KMP algorithm
    #region 28. Find the Index of the First Occurrence in a String
    // Broot force solution
    public int StrStr(string haystack, string needle)
    {
        var n1 = haystack.Length;
        var n2 = needle.Length;

        if (n1 < n2) return -1;

        for (int i = 0; i < n1; i++)
        {
            var valid = true;
            for (int j = 0; j < n2; j++)
            {
                if (i + j >= n1 || haystack[i + j] != needle[j])
                {
                    valid = false;
                    break;
                }
            }

            if (valid) return i;
        }

        return -1;
    }
    #endregion

    // 343. Integer Break
    // Given an integer n, break it into the sum of k positive integers, where k >= 2, and maximize the product of those integers.
    // Return the maximum product you can get.
    // Example 1: Input: n = 2 Output: 1 Explanation: 2 = 1 + 1, 1 × 1 = 1.
    // Example 2: Input: n = 10 Output: 36 Explanation: 10 = 3 + 3 + 4, 3 × 3 × 4 = 36.
    #region 343. Integer Break
    // 1D DP solution
    // Time complexity: O(n^2)
    public int IntegerBreak_DP(int n)
    {
        var dp = new int[n + 1];
        return dfs(n);

        int dfs(int a)
        {
            if (a == 1) return 1;
            if (dp[a] > 0) return dp[a];
            // Because k >= 2, we can't take n, because in this case the we have only one number
            // But if a < n, we can take a, because in this case we have at least two numbers, a and n - a
            var result = a < n ? a : 0; 
            for (int i = 1; i < a; i++)
            {
                result = Math.Max(result, i * dfs(a - i));
            }
            dp[a] = result;
            return result;
        }
    }

    // Greedy solution
    // Time complexity: O(n)
    // Идея: лучше всего разбивать число на как можно больше троек, но нельзя оставлять остаток 1
    // 7 = 3 + 4, 3 * 4 = 12
    // 8 = 3 + 3 + 2, 3 * 3 * 2 = 18
    // 9 = 3 + 3 + 3, 3 * 3 * 3 = 27
    // 10 = 3 + 3 + 4, 3 * 3 * 4 = 36
    public int IntegerBreak(int n)
    {
        if (n == 2) return 1;
        if (n == 3) return 2;
        if (n == 4) return 4;

        var result = 1;
        while (n > 4)
        {
            result *= 3;
            n -= 3;
        }

        return result * n;
    }
    #endregion

    // 1514. Path with Maximum Probability
    // You are given an undirected weighted graph of n nodes (0-indexed), represented by an edge list where edges[i] = [a, b] is an undirected edge
    // connecting the nodes a and b with a probability of success of traversing that edge succProb[i].
    // Given two nodes start and end, find the path with the maximum probability of success to go from start to end and return its success probability.
    // If there is no path from start to end, return 0. Your answer will be accepted if it differs from the correct answer by at most 1e-5.
    // Note: вероятность успеха пути - это произведение вероятностей успеха всех рёбер на этом пути.
    // Almost classic Dijkstra's algorithm
    #region 1514. Path with Maximum Probability
    public double MaxProbability(int n, int[][] edges, double[] succProb, int start_node, int end_node)
    {
        var adj = new List<(int i, double p)>[n];
        for (int i = 0; i < edges.Length; i++)
        {
            var a = edges[i][0];
            var b = edges[i][1];
            if (adj[a] is null) adj[a] = new List<(int i, double p)>();
            if (adj[b] is null) adj[b] = new List<(int i, double p)>();
            adj[a].Add((b, succProb[i]));
            adj[b].Add((a, succProb[i]));
        }
        var probability = new double[n];
        var heap = new PriorityQueue<int, double>();
        heap.Enqueue(start_node, -1.0);
        probability[start_node] = 1.0;
        while (heap.Count > 0)
        {
            //var a = heap.Dequeue();
            heap.TryDequeue(out int a, out double p);
            p = -p;
            // оптимизация: если мы уже нашли путь с большей вероятностью, нет смысла идти дальше
            // но без этого тоже работает
            if (probability[a] > p) continue; 

            if (a == end_node) return probability[a]; // early exit

            if (adj[a] is null) continue;

            foreach (var b in adj[a])
            {
                var newP = probability[a] * b.p;
                if (probability[b.i] < newP)
                {
                    probability[b.i] = newP;
                    heap.Enqueue(b.i, -probability[b.i]);
                }
            }
        }

        return probability[end_node];
    }
    #endregion

    // 2642. Design Graph With Shortest Path Calculator
    // There is a directed weighted graph that consists of n nodes numbered from 0 to n - 1.
    // The edges of the graph are initially represented by the given array edges where edges[i] = [fromi, toi, edgeCosti]
    // meaning that there is an edge from fromi to toi with the cost edgeCosti.
    // Implement the Graph class:
    // - Graph(int n, int[][] edges) initializes the object with n nodes and the given edges.
    // - addEdge(int[] edge) adds an edge to the list of edges where edge = [from, to, edgeCost].
    //   It is guaranteed that there is no edge between the two nodes before adding this one.
    // - int shortestPath(int node1, int node2) returns the minimum cost of a path from node1 to node2.
    //   If no path exists, return -1. The cost of a path is the sum of the costs of the edges in the path.
    // HARD
    // Classic Dijkstra's algorithm
    #region 2642. Design Graph With Shortest Path Calculator
    public class Graph
    {
        private int _n;
        private List<(int, int)>[] _adj;
        public Graph(int n, int[][] edges)
        {
            _n = n;
            _adj = new List<(int, int)>[n];
            for (int i = 0; i < edges.Length; i++)
            {
                var a = edges[i][0];
                var b = edges[i][1];
                var cost = edges[i][2];
                if (_adj[a] is null) _adj[a] = new List<(int, int)>();

                _adj[a].Add((b, cost));
            }
        }

        public void AddEdge(int[] edge)
        {
            var a = edge[0];
            var b = edge[1];
            var cost = edge[2];
            if (_adj[a] is null) _adj[a] = new List<(int, int)>();
            _adj[a].Add((b, cost));
        }

        public int ShortestPath(int node1, int node2)
        {
            var cost = new int[_n];
            for (int i = 0; i < _n; i++)
            {
                cost[i] = int.MaxValue;
            }
            cost[node1] = 0;
            var heap = new PriorityQueue<int, int>();
            heap.Enqueue(node1, 0);
            while (heap.Count > 0)
            {
                heap.TryDequeue(out int a, out int aCost);
                if (aCost > cost[a]) continue;
                if (a == node2) return aCost;
                if (_adj[a] is null) continue;

                foreach (var (b, costB) in _adj[a])
                {
                    var newCost = cost[a] + costB;
                    if (cost[b] > newCost)
                    {
                        cost[b] = newCost;
                        heap.Enqueue(b, newCost);
                    }
                }
            }

            return cost[node2] == int.MaxValue ? -1 : cost[node2];
        }
    }
    #endregion

    // 3112. Minimum Time to Visit Disappearing Nodes
    // There is an undirected graph of n nodes.
    // You are given a 2D array edges, where edges[i] = [ui, vi, lengthi] describes an edge between node ui and node vi with a traversal time of lengthi units.
    // Additionally, you are given an array disappear, where disappear[i] denotes the time when the node i disappears from the graph and you won't be able to visit it.
    // Note that the graph might be disconnected and might contain multiple edges.
    // Return the array answer, with answer[i] denoting the minimum units of time required to reach node i from node 0.
    // If node i is unreachable from node 0 then answer[i] is -1.
    #region 3112. Minimum Time to Visit Disappearing Nodes
    // Classic Dijkstra's algorithm с доп условием
    public int[] MinimumTime(int n, int[][] edges, int[] disappear)
    {
        var adj = new List<(int, int)>[n];
        for (int i = 0; i < edges.Length; i++)
        {
            var a = edges[i][0];
            var b = edges[i][1];
            var t = edges[i][2];
            if (adj[a] is null) adj[a] = new List<(int, int)>();
            if (adj[b] is null) adj[b] = new List<(int, int)>();
            adj[a].Add((b, t));
            adj[b].Add((a, t));
        }

        var times = new int[n];
        for (int i = 1; i < n; i++)
        {
            times[i] = int.MaxValue;
        }
        var heap = new PriorityQueue<int, int>();

        heap.Enqueue(0, 0);
        while (heap.Count > 0)
        {
            heap.TryDequeue(out int a, out int t);
            if (adj[a] is null) continue;
            if (times[a] < t) continue;

            foreach (var (b, tb) in adj[a])
            {
                var newT = times[a] + tb;
                if (newT < disappear[b] && newT < times[b])
                {
                    times[b] = newT;
                    heap.Enqueue(b, newT);
                }
            }
        }

        for (int i = 1; i < n; i++)
        {
            if (times[i] == int.MaxValue)
            {
                times[i] = -1;
            }
        }
        return times;
    }
    #endregion

    // 1976. Number of Ways to Arrive at Destination
    #region 1976. Number of Ways to Arrive at Destination
    // Dijkstra's algorithm with counting the number of ways to reach each node
    // TODO
    #endregion

    // 1334. Find the City With the Smallest Number of Neighbors at a Threshold Distance
    // There are n cities numbered from 0 to n-1. Given the array edges where edges[i] = [fromi, toi, weighti]
    // represents a bidirectional and weighted edge between cities fromi and toi, and given the integer distanceThreshold.
    // Return the city with the smallest number of cities that are reachable through some path and whose distance is at most distanceThreshold,
    // If there are multiple such cities, return the city with the greatest number.
    // Notice that the distance of a path connecting cities i and j is equal to the sum of the edges' weights along that path.
    #region 1334. Find the City With the Smallest Number of Neighbors at a Threshold Distance
    // Dijkstra's algorithm 
    public int FindTheCity(int n, int[][] edges, int distanceThreshold)
    {
        var adj = new List<(int, int)>[n];
        for (int i = 0; i < edges.Length; i++)
        {
            var a = edges[i][0];
            var b = edges[i][1];
            var t = edges[i][2];
            if (adj[a] is null) adj[a] = new List<(int, int)>();
            if (adj[b] is null) adj[b] = new List<(int, int)>();
            adj[a].Add((b, t));
            adj[b].Add((a, t));
        }
        var min = int.MaxValue;
        var index = -1;
        for (int i = n - 1; i >= 0; i--)
        {
            var times = new int[n];
            for (int j = 0; j < n; j++)
            {
                times[j] = int.MaxValue;
            }
            times[i] = 0;

            var heap = new PriorityQueue<int, int>();
            heap.Enqueue(i, 0);
            while (heap.Count > 0)
            {
                heap.TryDequeue(out var a, out var ta);
                if (ta > times[a] || ta > distanceThreshold || adj[a] is null) continue;

                foreach (var (b, tb) in adj[a])
                {
                    var newT = ta + tb;
                    if (newT < times[b])
                    {
                        times[b] = newT;
                        heap.Enqueue(b, newT);
                    }
                }
            }

            var count = 0;
            for (int j = 0; j < n; j++)
            {
                if (j != i && times[j] <= distanceThreshold)
                {
                    count++;
                }
            }

            if (count < min)
            {
                min = count;
                index = i;
            }
        }

        return index;
    }
    #endregion


    // 882. Reachable Nodes In Subdivided Graph
    // You are given an undirected graph (the "original graph") with n nodes labeled from 0 to n - 1.
    // You decide to subdivide each edge in the graph into a chain of nodes, with the number of new nodes varying between each edge.
    // The graph is given as a 2D array of edges where edges[i] = [ui, vi, cnti] indicates that there is an edge between nodes ui and vi in the original graph,
    // and cnti is the total number of new nodes that you will subdivide the edge into. Note that cnti == 0 means you will not subdivide the edge.
    // To subdivide the edge [ui, vi], replace it with (cnti + 1) new edges and cnti new nodes.
    // The new nodes are x1, x2, ..., xcnti, and the new edges are [ui, x1], [x1, x2], [x2, x3], ..., [xcnti-1, xcnti], [xcnti, vi].
    // In this new graph, you want to know how many nodes are reachable from the node 0, where a node is reachable if the distance is maxMoves or less.
    // Given the original graph and maxMoves, return the number of nodes that are reachable from node 0 in the new graph.
    // По-русски: дан граф с вершинами. Для каждого ребра графа дано колчиство вершин, которые нужно добавить на это ребро, разделив ими ребро.
    // Например, есть ребро [u, v, 2] - в итоговом графе имеем u-1-2-v, то есть 4 вершины и 3 ребра.
    // HARD, Dijkstra
    #region 882. Reachable Nodes In Subdivided Graph
    // Идея: НЕ строить новый граф с новыми вершинами, т.к. их много и это будет дорого по времени
    // Нужно считать cnti как расстояние между вершинами, или более точно, дополнительное количество шагов, которые нужно сделать, чтобы добраться из ui в vi
    // Сначала обходим исходный граф Дейкстрой, находим за какое количество шагов можно дойти до каждой вершины
    // Далее, имея количество шагов для каждой вершины, для каждого ребра считаем сколько новых вершин на этом ребре достижимы
    public int ReachableNodes(int[][] edges, int maxMoves, int n)
    {
        var adj = new List<(int, int)>[n];
        for (int i = 0; i < edges.Length; i++)
        {
            var a = edges[i][0];
            var b = edges[i][1];
            var c = edges[i][2];
            if (adj[a] is null) adj[a] = new List<(int, int)>();
            if (adj[b] is null) adj[b] = new List<(int, int)>();
            adj[a].Add((b, c));
            adj[b].Add((a, c));
        }

        var dist = new int[n];
        for (int i = 1; i < n; i++)
        {
            dist[i] = int.MaxValue;
        }

        var heap = new PriorityQueue<int, int>();
        heap.Enqueue(0, 0);
        while (heap.Count > 0)
        {
            heap.TryDequeue(out var a, out var ca);
            //if (ca >= maxMoves) break; // с этим условием работает, но мне оно кажется каким-то мутным, поэтому закомментировал
            if (ca > dist[a] || adj[a] is null) continue;

            foreach (var (b, cb) in adj[a])
            {
                var newC = ca + cb + 1;
                if (dist[b] > newC)
                {
                    dist[b] = newC;
                    heap.Enqueue(b, newC);
                }
            }
        }

        var result = 0;
        for (int i = 0; i < edges.Length; i++) // считаем, до скольких новых вершин на каждом ребре мы можем дойти
        {
            var a = edges[i][0];
            var b = edges[i][1];
            var c = edges[i][2];
            var aLeft = 0;
            var bLeft = 0;
            if (dist[a] <= maxMoves) aLeft = maxMoves - dist[a];
            if (dist[b] <= maxMoves) bLeft = maxMoves - dist[b];

            result += Math.Min(bLeft + aLeft, c);
        }

        for (int i = 0; i < n; i++) // отдельно считаем, до каких исходных вершин мы дошли
        {
            if (dist[i] <= maxMoves) result++;
        }

        return result;
    }
    #endregion

    // 3341. Find Minimum Time to Reach Last Room I
    // There is a dungeon with n x m rooms arranged as a grid.
    // You are given a 2D array moveTime of size n x m, where moveTime[i][j] represents the minimum time in seconds after which the room opens and can be moved to.
    // You start from the room (0, 0) at time t = 0 and can move to an adjacent room. Moving between adjacent rooms takes exactly one second.
    // Return the minimum time to reach the room (n - 1, m - 1).
    // Two rooms are adjacent if they share a common wall, either horizontally or vertically.
    // Dijkstra's algorithm 
    #region 3341. Find Minimum Time to Reach Last Room I
    public int MinTimeToReach(int[][] moveTime)
    {
        var m = moveTime.Length;
        var n = moveTime[0].Length;
        var time = new int[m, n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                time[i, j] = int.MaxValue;
            }
        }
        time[0, 0] = 0; // Не важно, во сколько откроется комната [0,0], можно из нее идти сразу, судя по тестам
        var di = new int[] { 1, -1, 0, 0 };
        var dj = new int[] { 0, 0, 1, -1 };
        var heap = new PriorityQueue<(int i, int j), int>();
        //heap.Enqueue((0, 0), moveTime[0][0]); // Не важно, во сколько откроется комната [0,0], можно из нее идти сразу, судя по тестам
        heap.Enqueue((0, 0), 0); // Поэтому правильно так
        while (heap.Count > 0)
        {
            heap.TryDequeue(out var a, out var t);
            if (t > time[a.i, a.j]) continue;
            if (a.i == m - 1 && a.j == n - 1) break;

            for (int d = 0; d < 4; d++)
            {
                var bi = a.i + di[d];
                var bj = a.j + dj[d];
                if (bi < 0 || bi >= m || bj < 0 || bj >= n) continue;
                var newTime = Math.Max(t, moveTime[bi][bj]) + 1; // +1 шаг требуется для перехода между комнатами
                if (time[bi, bj] > newTime)
                {
                    time[bi, bj] = newTime;
                    heap.Enqueue((bi, bj), newTime);
                }
            }
        }
        return time[m - 1, n - 1] == int.MaxValue
            ? -1
            : time[m - 1, n - 1];
    }
    #endregion

    // 2290. Minimum Obstacle Removal to Reach Corner
    // You are given a 0-indexed 2D integer array grid of size m x n. Each cell has one of two values:
    // - 0 represents an empty cell,
    // - 1 represents an obstacle that may be removed.
    // You can move up, down, left, or right from and to an empty cell.
    // Return the minimum number of obstacles to remove so you can move from the upper left corner (0, 0) to the lower right corner (m - 1, n - 1).
    // HARD
    // TODO: есть какое-то более оптимальное решение через BFS 1-0.
    #region 2290. Minimum Obstacle Removal to Reach Corner
    // Dijkstra's algorithm 
    public int MinimumObstacles(int[][] grid)
    {
        var m = grid.Length;
        var n = grid[0].Length;
        var di = new int[] { 1, -1, 0, 0 };
        var dj = new int[] { 0, 0, 1, -1 };
        var dist = new int[m, n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                dist[i, j] = int.MaxValue;
            }
        }
        dist[0, 0] = 0;
        
        var heap = new PriorityQueue<(int i, int j), int>();
        heap.Enqueue((0, 0), dist[0, 0]);
        while (heap.Count > 0)
        {
            heap.TryDequeue(out var a, out var da);
            if (da > dist[a.i, a.j]) continue;
            if (a.i == m - 1 && a.j == n - 1) break;
            for (int d = 0; d < 4; d++)
            {
                var ii = a.i + di[d];
                var jj = a.j + dj[d];
                if (ii < 0 || ii >= m || jj < 0 || jj >= n) continue;
                var newDist = da + grid[ii][jj];
                if (dist[ii, jj] > newDist)
                {
                    dist[ii, jj] = newDist;
                    heap.Enqueue((ii, jj), newDist);
                }
            }
        }

        return dist[m - 1, n - 1];
    }
    #endregion

    // 2662. Minimum Cost of a Path With Special Roads
    // You are given an array start where start = [startX, startY] represents your initial position (startX, startY) in a 2D space.
    // You are also given the array target where target = [targetX, targetY] represents your target position (targetX, targetY).
    // The cost of going from a position (x1, y1) to any other position in the space (x2, y2) is |x2 - x1| + |y2 - y1|.
    // There are also some special roads. You are given a 2D array specialRoads where specialRoads[i] = [x1i, y1i, x2i, y2i, costi]
    // indicates that the ith special road goes in one direction from (x1i, y1i) to (x2i, y2i) with a cost equal to costi.
    // You can use each special road any number of times.
    // Return the minimum cost required to go from (startX, startY) to (targetX, targetY).
    // Dijkstra's algorithm 
    // Нестандартный Дейкстра: по-сути граф нужно строить налету
    // TODO: мой алгоритм слишом буквальный, есть какой-то попроще, говорят. Изучить.
    #region 2662. Minimum Cost of a Path With Special Roads
    // Идея: граф строится налету
    // Из текущей точки есть три варианта:
    // - Дойти сразу до target
    // - Дойти до ближайшей specialRoad
    // - Если текущая точка оказалась началом specialRoad, то можем также дойти до конца specialRoad
    public int MinimumCost(int[] start, int[] target, int[][] specialRoads)
    {
        var dist = new Dictionary<(int x, int y), int>();
        dist[(start[0], start[1])] = 0;
        var c0 = dst(start[0], start[1], target[0], target[1]);
        dist[(target[0], target[1])] = c0;

        var heap = new PriorityQueue<(int x, int y), int>(); 
        heap.Enqueue((start[0], start[1]), 0);
        while (heap.Count > 0)
        {
            heap.TryDequeue(out var curr, out var dcurr);
            if (dist.ContainsKey(curr) && dist[curr] < dcurr) continue;
            var tdst = dcurr + dst(curr.x, curr.y, target[0], target[1]); // Вариант пойти сразу в target
            if (tdst < dist[(target[0], target[1])])
            {
                dist[(target[0], target[1])] = tdst;
                heap.Enqueue((target[0], target[1]), tdst);
            }
            for (int i = 0; i < specialRoads.Length; i++)
            {
                var road = specialRoads[i];
                var ax = road[0];
                var ay = road[1];
                var bx = road[2];
                var by = road[3];
                var cost = road[4];
                if (ax == curr.x && ay == curr.y) // Вариант, когда текущая точка оказалась началом specialRoad
                {
                    var c = dcurr + cost;
                    if (!dist.ContainsKey((bx, by)) || dist[(bx, by)] > c)
                    {
                        dist[(bx, by)] = c;
                        heap.Enqueue((bx, by), c);
                    }
                }
                else // Вариант, когда можем дойти до ближайшей specialRoad
                {
                    var c = dcurr + dst(curr.x, curr.y, ax, ay);
                    if (!dist.ContainsKey((ax, ay)) || dist[(ax, ay)] > c)
                    {
                        dist[(ax, ay)] = c;
                        heap.Enqueue((ax, ay), c);
                    }
                }
            }
        }

        return dist[(target[0], target[1])];

        int dst(int x1, int y1, int x2, int y2)
        {
            return Math.Abs(x2 - x1) + Math.Abs(y2 - y1);
        }
    }
    #endregion

    // 3970. Shortest Path With At Most K Consecutive Identical Characters
    // You are given an integer n representing the number of nodes in a directed weighted graph, numbered from 0 to n - 1.
    // This is represented by a 2D integer array edges, where edges[i] = [ui, vi, wi] represents a directed edge from node ui to node vi with weight wi.
    // You are also given a string labels of length n, where labels[i] is the character assigned to node i, and an integer k.
    // Return the minimum total edge weight of a path from node 0 to node n - 1
    // such that the concatenation of the labels of the nodes along the path contains at most k consecutive identical characters.
    // If no valid path exists, return -1.
    #region 3970. Shortest Path With At Most K Consecutive Identical Characters
    // Идея: хранить только расстояние для каждой вершны недостаточно
    // Нужно хранить с привязкой к количеству одинаковых символов в текущем пути
    public int ShortestPath(int n, int[][] edges, string labels, int k)
    {
        var adj = new List<(int, int)>[n];
        foreach (var e in edges)
        {
            var a = e[0];
            var b = e[1];
            var w = e[2];
            if (adj[a] is null) adj[a] = new List<(int, int)>();
            adj[a].Add((b, w));
        }

        var dist = new int[n, k];

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < k; j++)
            {
                dist[i, j] = int.MaxValue;
            }
        }

        dist[0, 0] = 0;

        var heap = new PriorityQueue<(int a, int d, int c), int>();
        heap.Enqueue((0, 0, 0), 0);
        while (heap.Count > 0)
        {
            (var a, var da, var ka) = heap.Dequeue();
            if (dist[a, ka] < da || adj[a] is null) continue;
            // if (a == n - 1) return da; // Мутная оптимизация

            foreach (var (b, db) in adj[a])
            {
                var kb = labels[a] == labels[b] ? ka + 1 : 0;
                if (kb >= k) continue;
                var newD = da + db;
                if (newD < dist[b, kb])
                {
                    dist[b, kb] = newD;
                    heap.Enqueue((b, newD, kb), newD);
                }
            }
        }

        var result = int.MaxValue;
        for (int j = 0; j < k; j++)
        {
            result = Math.Min(result, dist[n - 1, j]);
        }
        return result == int.MaxValue ? -1 : result;
    }

    // Более оптимальная, но менее очевидная версия
    public int ShortestPath_earlyExit(int n, int[][] edges, string labels, int k)
    {
        var adj = new List<(int, int)>[n];
        foreach (var e in edges)
        {
            var a = e[0];
            var b = e[1];
            var w = e[2];
            if (adj[a] is null) adj[a] = new List<(int, int)>();
            adj[a].Add((b, w));
        }

        var dist = new int[n, k];

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < k; j++)
            {
                dist[i, j] = int.MaxValue;
            }
        }
        dist[0, 0] = 0;

        var heap = new PriorityQueue<(int a, int d, int c), int>();
        heap.Enqueue((0, 0, 0), 0);
        while (heap.Count > 0)
        {
            (var a, var da, var ka) = heap.Dequeue();
            if (dist[a, ka] < da) continue;
            if (a == n - 1) return da;
            if (adj[a] is null) continue;

            foreach (var (b, db) in adj[a])
            {
                var kb = labels[a] == labels[b] ? ka + 1 : 0;
                if (kb >= k) continue;
                var newD = da + db;
                if (newD < dist[b, kb])
                {
                    dist[b, kb] = newD;
                    heap.Enqueue((b, newD, kb), newD);
                }
            }
        }

        return -1;
    }
    #endregion

    // 505. The Maze II
    // There is a ball in a maze with empty spaces (represented as 0) and walls (represented as 1).
    // The ball can go through the empty spaces by rolling up, down, left or right, but it won't stop rolling until hitting a wall.
    // When the ball stops, it could choose the next direction.
    // Given the m x n maze, the ball's start position and the destination, where start = [startrow, startcol] and destination = [destinationrow, destinationcol],
    // return the shortest distance for the ball to stop at the destination.
    // If the ball cannot stop at destination, return -1.
    // The distance is the number of empty spaces traveled by the ball from the start position (excluded) to the destination (included).
    // You may assume that the borders of the maze are all walls (see examples).
    // 
    // Dijkstra's algorithm, grid graph, неявный граф.
    // ВАЖНО: если граф неявный, не пытаться построить его полностью заранее, как правило лучше строить налету
    #region 505. The Maze II
    public int ShortestDistance(int[][] maze, int[] start, int[] destination)
    {
        var m = maze.Length;
        var n = maze[0].Length;
        var di = new int[] { 1, -1, 0, 0 };
        var dj = new int[] { 0, 0, 1, -1 };
        var dist = new int[m, n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                dist[i, j] = int.MaxValue;
            }
        }
        dist[start[0], start[1]] = 0;
        var heap = new PriorityQueue<(int i, int j), int>();
        heap.Enqueue((start[0], start[1]), 0);
        while (heap.Count > 0)
        {
            heap.TryDequeue(out var a, out var da);
            if (da > dist[a.i, a.j]) continue;
            if (a.i == destination[0] && a.j == destination[1]) return da;

            for (int d = 0; d < 4; d++)
            {
                var bi = a.i;
                var bj = a.j;
                var db = da;
                var wi = a.i + di[d];
                var wj = a.j + dj[d];

                // find wall, катимся до стены в этом направлении
                while (wi >= 0 && wi < m && wj >= 0 && wj < n && maze[wi][wj] == 0)
                {
                    bi = wi;
                    bj = wj;
                    db++;
                    wi += di[d];
                    wj += dj[d];
                }

                if (db == da) continue; // не нашли следущую клетку в эту сторону (сразу уперлись в стену)

                if (db < dist[bi, bj])
                {
                    dist[bi, bj] = db;
                    heap.Enqueue((bi, bj), db);
                }
            }
        }

        return -1;
    }
    #endregion


    // 3650. Minimum Cost Path with Edge Reversals
    // You are given a directed, weighted graph with n nodes labeled from 0 to n - 1,
    // and an array edges where edges[i] = [ui, vi, wi] represents a directed edge from node ui to node vi with cost wi.
    // Each node ui has a switch that can be used at most once: when you arrive at ui and have not yet used its switch,
    // you may activate it on one of its incoming edges vi → ui reverse that edge to ui → vi and immediately traverse it.
    // The reversal is only valid for that single move, and using a reversed edge costs 2 * wi.
    // Return the minimum total cost to travel from node 0 to node n - 1. If it is not possible, return -1.
    // Dijkstra's algorithm
    // В условии непонятн написано: switch можно использовать для КАЖДОЙ вершины один раз, а не один раз за весь путь.
    #region 3650. Minimum Cost Path with Edge Reversals
    // Идея: switch представляет собой обратный список связанности с двойной стоимостью
    public int MinCost(int n, int[][] edges)
    {
        var adj = new List<(int i, int d)>[n];
        var rev = new List<(int i, int d)>[n];

        foreach (var e in edges)
        {
            var a = e[0];
            var b = e[1];
            var w = e[2];
            if (adj[a] is null) adj[a] = new List<(int i, int d)>();
            if (rev[b] is null) rev[b] = new List<(int i, int d)>();

            adj[a].Add((b, w));
            rev[b].Add((a, w + w)); // этот список у нас будет заменять switch
        }

        var dist = new int[n];
        for (int i = 1; i < n; i++)
        {
            dist[i] = int.MaxValue;
        }

        var heap = new PriorityQueue<int, int>();
        heap.Enqueue(0, 0);
        while (heap.Count > 0)
        {
            heap.TryDequeue(out var a, out var ad);
            if (ad > dist[a]) continue;
            if (a == n - 1) return ad;
            if (adj[a] is not null)
            {
                foreach (var b in adj[a])
                {
                    var newD = ad + b.d;
                    if (newD < dist[b.i])
                    {
                        dist[b.i] = newD;
                        heap.Enqueue(b.i, newD);
                    }
                }
            }
            if (rev[a] is not null) 
            {
                // Рассматриваем обратные ребра, т.е. используем switch
                // Мы так можем делать, т.к. в оптимальном пути не может быть два перехода из одной и той же вершины
                // Иначе мы имели бы цикл, который можно просто выкинуть
                // Таким образом мы гарантируем, что switch для этой вершины выполнится максимум один раз.
                foreach (var b in rev[a])
                {
                    var newD = ad + b.d;
                    if (newD < dist[b.i])
                    {
                        dist[b.i] = newD;
                        heap.Enqueue(b.i, newD);
                    }
                }
            }
        }

        return -1;
    }
    #endregion

    // 2093. Minimum Cost to Reach City With Discounts
    // A series of highways connect n cities numbered from 0 to n - 1.
    // You are given a 2D integer array highways where highways[i] = [city1i, city2i, tolli] indicates that there is a highway that connects city1i and city2i,
    // allowing a car to go from city1i to city2i and vice versa for a cost of tolli.
    // You are also given an integer discounts which represents the number of discounts you have.
    // You can use a discount to travel across the ith highway for a cost of tolli / 2 (integer division).
    // Each discount may only be used once, and you can only use at most one discount per highway.
    // Return the minimum total cost to go from city 0 to city n - 1, or -1 if it is not possible to go from city 0 to city n - 1.
    // Dijkstra's algorithm
    #region 2093. Minimum Cost to Reach City With Discounts
    public int MinimumCost(int n, int[][] highways, int discounts)
    {
        var adj = new List<(int, int)>[n];
        foreach (var h in highways)
        {
            var a = h[0];
            var b = h[1];
            var t = h[2];
            if (adj[a] is null) adj[a] = new List<(int, int)>();
            if (adj[b] is null) adj[b] = new List<(int, int)>();
            adj[a].Add((b, t));
            adj[b].Add((a, t));
        }

        var dist = new int[n, discounts + 1];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j <= discounts; j++)
                dist[i, j] = int.MaxValue;
        }
        dist[0, 0] = 0;
        var heap = new PriorityQueue<(int i, int disc), int>();
        heap.Enqueue((0, 0), 0);
        while (heap.Count > 0)
        {
            heap.TryDequeue(out var a, out var ad);
            if (ad > dist[a.i, a.disc]) continue;
            if (a.i == n - 1) return ad;
            if (adj[a.i] is null) continue;

            foreach (var (bi, bd) in adj[a.i])
            {
                var newD = ad + bd;
                if (newD < dist[bi, a.disc])
                {
                    dist[bi, a.disc] = newD;
                    heap.Enqueue((bi, a.disc), newD);
                }
                if (a.disc < discounts)
                {
                    var newDDisc = ad + (bd / 2);
                    if (newDDisc < dist[bi, a.disc + 1])
                    {
                        dist[bi, a.disc + 1] = newDDisc;
                        heap.Enqueue((bi, a.disc + 1), newDDisc);
                    }
                }
            }
        }

        return -1;
    }
    #endregion

    // 3342. Find Minimum Time to Reach Last Room II
    // There is a dungeon with n x m rooms arranged as a grid.
    // You are given a 2D array moveTime of size n x m, where moveTime[i][j] represents the minimum time in seconds when you can start moving to that room.
    // You start from the room (0, 0) at time t = 0 and can move to an adjacent room.
    // Moving between adjacent rooms takes one second for one move and two seconds for the next, alternating between the two.
    // Return the minimum time to reach the room (n - 1, m - 1).
    // Two rooms are adjacent if they share a common wall, either horizontally or vertically.
    // Dijkstra's algorithm, grid
    #region 3342. Find Minimum Time to Reach Last Room II
    // TODO: в куче odd не нужен, т.к. в клетку можно прийти только за четное колчичество шагов
    // т.е. из клетки всегда стоимость перехода постоянная (либо всегда 1, либо всегда 2)
    // Это можно определить по (i+j)%2 + 1, то есть хранить и передавать odd необязательно
    public int MinTimeToReach2(int[][] moveTime)
    {
        var m = moveTime.Length;
        var n = moveTime[0].Length;

        var dist = new int[m, n, 2];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                dist[i, j, 0] = int.MaxValue;
                dist[i, j, 1] = int.MaxValue;
            }
        }
        dist[0, 0, 0] = 0;

        var di = new int[] { 1, -1, 0, 0 };
        var dj = new int[] { 0, 0, 1, -1 };
        var heap = new PriorityQueue<(int i, int j, int odd), int>();
        heap.Enqueue((0, 0, 0), 0);
        while (heap.Count > 0)
        {
            heap.TryDequeue(out var a, out var at);
            if (at > dist[a.i, a.j, a.odd]) continue;
            if (a.i == m - 1 && a.j == n - 1) return at;

            for (int d = 0; d < 4; d++)
            {
                var bi = a.i + di[d];
                var bj = a.j + dj[d];
                if (bi < 0 || bi >= m || bj < 0 || bj >= n) continue;

                var bOdd = (a.odd + 1) % 2;
                var newT = Math.Max(at, moveTime[bi][bj]) + a.odd + 1;
                if (newT < dist[bi, bj, bOdd])
                {
                    dist[bi, bj, bOdd] = newT;
                    heap.Enqueue((bi, bj, bOdd), newT);
                }
            }
        }

        return -1;
    }
    #endregion

    // 2976. Minimum Cost to Convert String I
    // You are given two 0-indexed strings source and target, both of length n and consisting of lowercase English letters.
    // You are also given two 0-indexed character arrays original and changed, and an integer array cost,
    // where cost[i] represents the cost of changing the character original[i] to the character changed[i].
    // You start with the string source. In one operation, you can pick a character x from the string
    // and change it to the character y at a cost of z if there exists any index j such that cost[j] == z, original[j] == x, and changed[j] == y.
    // Return the minimum cost to convert the string source to the string target using any number of operations. If it is impossible to convert source to target, return -1.
    // Note that there may exist indices i, j such that original[j] == original[i] and changed[j] == changed[i].
    // Dijkstra's algorithm
    #region 2976. Minimum Cost to Convert String I
    // TODO: потенциальная оптимизация: после вычисления путей от 'a', например, до 'z', у нас уже есть все оптимальные пути от 'a' до других символов
    // Потенциально их сразу можно поместить в кеш.
    public long MinimumCost(string source, string target, char[] original, char[] changed, int[] cost)
    {
        var adj = new List<(int i, int c)>[26];
        for (int i = 0; i < original.Length; i++)
        {
            var a = original[i] - 'a';
            var b = changed[i] - 'a';
            var c = cost[i];

            if (adj[a] is null) adj[a] = new List<(int i, int c)>();
            adj[a].Add((b, c));
        }
        var cache = new Dictionary<(int, int), int>();
        long result = 0;
        for (int i = 0; i < source.Length; i++)
        {
            var start = source[i] - 'a';
            var end = target[i] - 'a';

            if (cache.ContainsKey((start, end)))
            {
                result += cache[(start, end)];
                continue;
            }

            var dist = new int[26];
            for (int j = 0; j < 26; j++)
            {
                dist[j] = int.MaxValue;
            }
            dist[start] = 0;
            var heap = new PriorityQueue<int, int>();
            heap.Enqueue(start, 0);
            var found = false;
            while (heap.Count > 0)
            {
                heap.TryDequeue(out var a, out var ad);
                if (ad > dist[a]) continue;
                if (a == end)
                {
                    cache[(start, end)] = ad;
                    result += ad;
                    found = true;
                    break;
                }
                if (adj[a] is null) continue;

                foreach (var b in adj[a])
                {
                    var newD = ad + b.c;
                    if (newD < dist[b.i])
                    {
                        dist[b.i] = newD;
                        heap.Enqueue(b.i, newD);
                    }
                }
            }

            if (!found)
            {
                return -1;
            }
        }

        return result;
    }
    #endregion


    // 684. Redundant Connection
    // In this problem, a tree is an undirected graph that is connected and has no cycles.
    // You are given a graph that started as a tree with n nodes labeled from 1 to n, with one additional edge added.
    // The added edge has two different vertices chosen from 1 to n, and was not an edge that already existed.
    // The graph is represented as an array edges of length n where edges[i] = [ai, bi] indicates that there is an edge between nodes ai and bi in the graph.
    // Return an edge that can be removed so that the resulting graph is a tree of n nodes. If there are multiple answers, return the answer that occurs last in the input.
    // Union-Find - bad example
    #region 684. Redundant Connection
    public int[] FindRedundantConnection(int[][] edges)
    {
        var n = edges.Length;
        var children = new List<int>[n];
        var parent = new int[n];
        for (int i = 0; i < n; i++)
        {
            parent[i] = i;
            children[i] = new List<int> { i };
        }

        foreach (var e in edges)
        {
            var a = e[0] - 1;
            var b = e[1] - 1;
            if (parent[a] == parent[b]) return e;
            var pa = parent[a];
            var pb = parent[b];

            if (children[pa].Count < children[pb].Count) // always move smaller list
                (pa, pb) = (pb, pa);

            if (children[pb].Count > 0)
            {
                foreach (var child in children[pb])
                {
                    parent[child] = pa;
                    children[pa].Add(child);
                }
                children[pb].Clear();
            }
        }

        return null;
    }
    #endregion

    // 1559. Detect Cycles in 2D Grid
    // Given a 2D array of characters grid of size m x n, you need to find if there exists any cycle consisting of the same value in grid.
    // A cycle is a path of length 4 or more in the grid that starts and ends at the same cell.
    // From a given cell, you can move to one of the cells adjacent to it - in one of the four directions (up, down, left, or right),
    // if it has the same value of the current cell.
    // Also, you cannot move to the cell that you visited in your last move.
    // For example, the cycle (1, 1) -> (1, 2) -> (1, 1) is invalid because from (1, 2) we visited (1, 1) which was the last visited cell.
    // Return true if any cycle of the same value exists in grid, otherwise, return false.
    #region 1559. Detect Cycles in 2D Grid
    public bool ContainsCycle(char[][] grid)
    {
        var m = grid.Length;
        var n = grid[0].Length;
        var visited = new bool[m, n];
        var di = new int[] { 1, -1, 0, 0 };
        var dj = new int[] { 0, 0, 1, -1 };
        var queue = new Queue<(int i, int j)>();
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                if (visited[i, j]) continue;

                queue.Enqueue((i, j));
                while (queue.Count > 0)
                {
                    var (ai, aj) = queue.Dequeue();
                    if (visited[ai, aj]) return true;
                    visited[ai, aj] = true;

                    for (int d = 0; d < 4; d++)
                    {
                        var bi = ai + di[d];
                        var bj = aj + dj[d];
                        if (bi < 0 || bi >= m || bj < 0 || bj >= n) continue;
                        if (visited[bi, bj]) continue;
                        if (grid[bi][bj] == grid[ai][aj])
                        {
                            queue.Enqueue((bi, bj));
                        }
                    }
                }
            }
        }

        return false;
    }
    #endregion


    // 802. Find Eventual Safe States
    // There is a directed graph of n nodes with each node labeled from 0 to n - 1.
    // The graph is represented by a 0-indexed 2D integer array graph where graph[i] is an integer array of nodes adjacent to node i,
    // meaning there is an edge from node i to each node in graph[i].
    // A node is a terminal node if there are no outgoing edges.
    // A node is a safe node if every possible path starting from that node leads to a terminal node (or another safe node).
    // Return an array containing all the safe nodes of the graph. The answer should be sorted in ascending order.
    // Cycle detection in directed graph, DFS
    #region 802. Find Eventual Safe States
    // Идея: если вершина небезопасна, значит есть цикл, который так или иначе снова к ней вернется
    public IList<int> EventualSafeNodes(int[][] graph)
    {
        var n = graph.Length;
        var isSafe = new bool?[n];
        for (int i = 0; i < n; i++)
        {
            dfs(i);
        }

        var result = new List<int>();
        for (int i = 0; i < n; i++)
        {
            if (isSafe[i] == true) result.Add(i);
        }
        return result;

        bool dfs(int a)
        {
            if (isSafe[a].HasValue) return isSafe[a].Value; // либо вершина уже проверена и безопасна, либо цикл
            isSafe[a] = false; // изначально считаем, что вершина не безопасна

            foreach (var b in graph[a])
            {
                if (!dfs(b)) return false;
            }

            isSafe[a] = true;
            return true;
        }
    }
    public IList<int> EventualSafeNodes_HashMap(int[][] graph)
    {
        var n = graph.Length;
        var cache = new Dictionary<int, bool>();

        for (int i = 0; i < n; i++)
        {
            dfs(i);
        }

        var result = new List<int>();
        for (int i = 0; i < n; i++)
        {
            if (cache[i]) result.Add(i);
        }
        return result;

        bool dfs(int a)
        {
            if (cache.TryGetValue(a, out bool isSafe))
            {
                return isSafe; // либо вершина уже проверена и безопасна, либо цикл
            }
            cache[a] = false; // изначально считаем, что вершина не безопасна
            var res = true;
            foreach (var b in graph[a])
            {
                if (!dfs(b)) res = false;
            }

            cache[a] = res;
            return res;
        }
    }
    #endregion


    // 2360. Longest Cycle in a Graph
    // You are given a directed graph of n nodes numbered from 0 to n - 1, where each node has at most one outgoing edge.
    // The graph is represented with a given 0-indexed array edges of size n, indicating that there is a directed edge from node i to node edges[i].
    // If there is no outgoing edge from node i, then edges[i] == -1.
    // Return the length of the longest cycle in the graph. If no cycle exists, return -1.
    // A cycle is a path that starts and ends at the same node.
    // HARD
    // Cycle detection in directed graph, DFS
    #region 2360. Longest Cycle in a Graph
    // TODO: решить без рекурсии
    // Идея: поскольку из каждой вершины существует только один путь, то не нем может быть не более одного цикла
    // Идем по пути, как только встречаем вершину, которая уже была посещена, значит мы нашли цикл и вершину , на которой цикл замыкается
    // Возвращаем вершину, на которой замыкается цикл и длину пути до нее. 
    // Выше по стеку, как только снова встречаем эту вершину, нам становится известна длина цикла, обновляем глобальный результат
    public int LongestCycle(int[] edges)
    {
        var n = edges.Length;
        var visited = new bool[n];
        var result = -1;
        for (int i = 0; i < n; i++)
        {
            dfs(i);
        }

        return result;

        (int b, int dist) dfs(int a)
        {
            if (a < 0) return (-1, -1);
            if (visited[a]) return (a, 0);
            visited[a] = true;

            var (bi, bd) = dfs(edges[a]);
            if (bd < 0)
            {
                return (-1, -1);
            }
            bd += 1;
            if (bi == a)
            {
                result = Math.Max(result, bd);
            }

            return (bi, bd);
        }
    }
    #endregion


    // 990. Satisfiability of Equality Equations
    // You are given an array of strings equations that represent relationships between variables
    // where each string equations[i] is of length 4 and takes one of two different forms: "xi==yi" or "xi!=yi".
    // Here, xi and yi are lowercase letters (not necessarily different) that represent one-letter variable names.
    // Return true if it is possible to assign integers to variable names so as to satisfy all the given equations, or false otherwise.
    // Union-Find
    #region 990. Satisfiability of Equality Equations
    public bool EquationsPossible(string[] equations)
    {
        var parent = new int[26];
        var size = new int[26];
        for (int i = 0; i < 26; i++)
        {
            parent[i] = i;
            size[i] = 1;
        }

        var notEqual = new List<(int, int)>();
        foreach (var e in equations)
        {
            var a = e[0] - 'a';
            var b = e[3] - 'a';
            var isEqual = e[1] == '=';
            if (!isEqual)
            {
                if (a == b) return false;
                notEqual.Add((a, b));
                continue;
            }
            union(a, b);
        }

        foreach (var (a, b) in notEqual)
        {
            if (equal(a, b)) return false;
        }

        return true;

        int find(int a)
        {
            if (parent[a] != a)
                parent[a] = find(parent[a]);

            return parent[a];
        }

        void union(int a, int b)
        {
            var pa = find(a);
            var pb = find(b);

            if (pa == pb) return;
            if (size[pa] < size[pb])
                (pa, pb) = (pb, pa);

            parent[pb] = pa;
            size[pa] += size[pb];
        }

        bool equal(int a, int b)
        {
            var pa = find(a);
            var pb = find(b);
            return pa == pb;
        }
    }
    #endregion

    // 457. Circular Array Loop
    // You are playing a game involving a circular array of non-zero integers nums.
    // Each nums[i] denotes the number of indices forward/backward you must move if you are located at index i:
    // - If nums[i] is positive, move nums[i] steps forward, and
    // - If nums[i] is negative, move abs(nums[i]) steps backward.
    // Since the array is circular, you may assume that moving forward from the last element puts you on the first element,
    // and moving backwards from the first element puts you on the last element.
    // A cycle in the array consists of a sequence of indices seq of length k where:
    // - Following the movement rules above results in the repeating index sequence: seq[0] -> seq[1] -> ... -> seq[k - 1] -> seq[0] -> ...
    // - Every nums[seq[j]] is either all positive or all negative.
    // - k > 1
    // Return true if there is a cycle in nums, or false otherwise.
    // Cycle detection in directed graph, slow/fast pointers
    #region 457. Circular Array Loop
    // Not optimal
    // Target: Complexity O(n), Space: O(1)
    public bool CircularArrayLoop(int[] nums)
    {
        var n = nums.Length;
        var visited = new bool[n];
        for (int i = 0; i < n; i++)
        {
            if (visited[i]) continue;
            var negative = nums[i] < 0;
            var slow = i;
            var fast = next(i);
            if (slow == fast) continue;
            var result = true;
            while (slow != fast)
            {
                if ((negative && nums[fast] > 0) || (!negative && nums[fast] < 0))
                {
                    result = false;
                    break;
                }
                visited[fast] = true;
                var nextFast = next(fast);
                if (fast == nextFast)
                {
                    result = false;
                    break;
                }
                if ((negative && nums[nextFast] > 0) || (!negative && nums[nextFast] < 0))
                {
                    result = false;
                    break;
                }
                visited[nextFast] = true;
                fast = next(nextFast);
                if (fast == nextFast)
                {
                    result = false;
                    break;
                }

                slow = next(slow);
            }

            if (result) return true;
        }

        return false;

        int next(int i)
        {
            var next = i + nums[i];
            while (next < 0) next += n;
            while (next >= n) next -= n;
            return next;
        }
    }
    #endregion

    // 207. Course Schedule
    // There are a total of numCourses courses you have to take, labeled from 0 to numCourses - 1.
    // You are given an array prerequisites where prerequisites[i] = [ai, bi] indicates that you must take course bi first if you want to take course ai.
    // - For example, the pair [0, 1], indicates that to take course 0 you have to first take course 1.
    // Return true if you can finish all courses. Otherwise, return false.
    // Cycle detection in directed graph, DFS
    #region 207. Course Schedule
    public bool CanFinish(int numCourses, int[][] prerequisites)
    {
        var n = numCourses;
        var adj = new List<int>[n];
        foreach (var e in prerequisites)
        {
            var a = e[1];
            var b = e[0];
            if (adj[a] is null) adj[a] = new List<int>();
            adj[a].Add(b);
        }

        var canFinish = new bool?[n];
        for (int i = 0; i < n; i++)
        {
            if (!dfs(i)) return false;
        }

        return true;

        bool dfs(int a)
        {
            if (canFinish[a].HasValue) return canFinish[a].Value;

            canFinish[a] = false;
            if (adj[a] is not null)
            {
                foreach (var b in adj[a])
                {
                    if (!dfs(b)) return false;
                }
            }
            canFinish[a] = true;
            return true;
        }
    }
    #endregion

    // 1059. All Paths from Source Lead to Destination
    // Given the edges of a directed graph where edges[i] = [ai, bi] indicates there is an edge between nodes ai and bi, and two nodes source and destination of this graph,
    // determine whether or not all paths starting from source eventually, end at destination, that is:
    // - At least one path exists from the source node to the destination node
    // - If a path exists from the source node to a node with no outgoing edges, then that node is equal to destination.
    // - The number of possible paths from source to destination is a finite number. (то есть, нет циклов)
    // Return true if and only if all roads from source lead to destination.
    // Cycle detection in directed graph, DFS
    #region 1059. All Paths from Source Lead to Destination
    public bool LeadsToDestination(int n, int[][] edges, int source, int destination)
    {
        var adj = new List<int>[n];
        foreach (var e in edges)
        {
            var a = e[0];
            var b = e[1];
            if (adj[a] is null) adj[a] = new List<int>();
            adj[a].Add(b);
        }

        var cache = new bool?[n];
        return dfs(source);

        bool dfs(int a)
        {
            if (cache[a].HasValue) return cache[a].Value;

            cache[a] = false;
            if (adj[a] is null)
            {
                if (a == destination)
                {
                    cache[a] = true;
                    return true;
                }

                return false;
            }

            foreach (var b in adj[a])
            {
                if (!dfs(b)) return false;
            }

            cache[a] = true;
            return true;
        }
    }
    #endregion

    // 2077. Paths in Maze That Lead to Same Room
    #region 2077. Paths in Maze That Lead to Same Room
    // TODO, дичь
    #endregion

    // 1136. Parallel Courses
    // You are given an integer n, which indicates that there are n courses labeled from 1 to n.
    // You are also given an array relations where relations[i] = [prevCoursei, nextCoursei],
    // representing a prerequisite relationship between course prevCoursei and course nextCoursei:
    // course prevCoursei has to be taken before course nextCoursei.
    // In one semester, you can take any number of courses as long as you have taken all the prerequisites in the previous semester for the courses you are taking.
    // Return the minimum number of semesters needed to take all courses. If there is no way to take all the courses, return -1.
    // Topological sort, cycle detection in directed graph, DFS
    #region 1136. Parallel Courses
    // Идея: минимальное количество семестров равно максимальнй длине пути в графе. Если есть цикл, то вернуть -1
    public int MinimumSemesters(int n, int[][] relations)
    {
        var adj = new List<int>[n];
        foreach (var e in relations)
        {
            var a = e[0] - 1;
            var b = e[1] - 1;
            if (adj[a] is null) adj[a] = new List<int>();
            adj[a].Add(b);
        }
        var dist = new int?[n];
        var result = -1;
        for (int i = 0; i < n; i++)
        {
            var r = dfs(i);
            if (r < 0) return -1;
            result = Math.Max(result, r);
        }

        return result;

        int dfs(int a)
        {
            if (dist[a].HasValue) return dist[a].Value;
            if (adj[a] is null)
            {
                dist[a] = 1;
                return 1;
            }

            dist[a] = -1;
            var dst = -1;
            foreach (var b in adj[a])
            {
                var res = dfs(b);
                if (res < 0) return -1;

                dst = Math.Max(dst, res + 1);
            }

            dist[a] = dst;
            return dst;
        }
    }
    #endregion

    // 2115. Find All Possible Recipes from Given Supplies
    // You have information about n different recipes. You are given a string array recipes and a 2D string array ingredients.
    // The ith recipe has the name recipes[i], and you can create it if you have all the needed ingredients from ingredients[i].
    // A recipe can also be an ingredient for other recipes, i.e., ingredients[i] may contain a string that is in recipes.
    // You are also given a string array supplies containing all the ingredients that you initially have, and you have an infinite supply of all of them.
    // Return a list of all the recipes that you can create. You may return the answer in any order.
    // Note that two recipes may contain each other in their ingredients.
    // Cycle detection in directed graph, DFS, Topological sort
    #region 2115. Find All Possible Recipes from Given Supplies
    public IList<string> FindAllRecipes(string[] recipes, IList<IList<string>> ingredients, string[] supplies)
    {
        var adj = new Dictionary<string, IList<string>>();
        for (int i = 0; i < ingredients.Count; i++)
        {
            adj[recipes[i]] = ingredients[i];
        }

        foreach (var s in supplies)
        {
            adj[s] = null;
        }

        var isValid = new Dictionary<string, bool>();
        var result = new List<string>();

        foreach (var r in recipes)
        {
            if (dfs(r))
            {
                result.Add(r);
            }
        }

        return result;

        bool dfs(string a)
        {
            if (isValid.ContainsKey(a)) return isValid[a];
            if (!adj.ContainsKey(a))
            {
                isValid[a] = false;
                return false;
            }
            if (adj[a] is null || adj[a].Count == 0)
            {
                isValid[a] = true;
                return true;
            }
            isValid[a] = false;

            foreach (var b in adj[a])
            {
                if (!dfs(b)) return false;
            }

            isValid[a] = true;
            return true;
        }
    }
    #endregion

    // 565. Array Nesting
    // You are given an integer array nums of length n where nums is a permutation of the numbers in the range [0, n - 1].
    // You should build a set s[k] = {nums[k], nums[nums[k]], nums[nums[nums[k]]], ... } subjected to the following rule:
    // - The first element in s[k] starts with the selection of the element nums[k] of index = k.
    // - The next element in s[k] should be nums[nums[k]], and then nums[nums[nums[k]]], and so on.
    // - We stop adding right before a duplicate element occurs in s[k].
    // Return the longest length of a set s[k].
    // Cycle detection in directed graph, DFS
    #region 565. Array Nesting
    // TODO: реализовать итеративное решение, вроде как оно должно быть проще. Важный нюанс: в этом решении есть риск переполнения стека
    public int ArrayNesting(int[] nums)
    {
        var n = nums.Length;
        var dist = new int?[n];
        var result = 0;
        for (int i = 0; i < n; i++)
        {
            result = Math.Max(result, dfs(i));
        }

        return result;

        int dfs(int a)
        {
            if (dist[a].HasValue) return dist[a].Value;
            dist[a] = 0;
            var res = dfs(nums[a]) + 1;
            dist[a] = res;
            return res;
        }
    }
    #endregion

    // 2359. Find Closest Node to Given Two Nodes
    // You are given a directed graph of n nodes numbered from 0 to n - 1, where each node has at most one outgoing edge.
    // The graph is represented with a given 0-indexed array edges of size n, indicating that there is a directed edge from node i to node edges[i].
    // If there is no outgoing edge from i, then edges[i] == -1.
    // You are also given two integers node1 and node2.
    // Return the index of the node that can be reached from both node1 and node2,
    // such that the maximum between the distance from node1 to that node, and from node2 to that node is minimized.
    // If there are multiple answers, return the node with the smallest index, and if no possible answer exists, return -1.
    // Note that edges may contain cycles.
    #region 2359. Find Closest Node to Given Two Nodes
    public int ClosestMeetingNode(int[] edges, int node1, int node2)
    {
        var n = edges.Length;
        var distA = new int?[n];
        var i = node1;
        var dst = 0;
        while (i >= 0 && i < n && !distA[i].HasValue)
        {
            distA[i] = dst;
            dst++;
            i = edges[i];
        }

        var distB = new int?[n];
        i = node2;
        dst = 0;
        while (i >= 0 && i < n && !distB[i].HasValue)
        {
            distB[i] = dst;
            dst++;
            i = edges[i];
        }

        var result = -1;
        var min = int.MaxValue;
        for (int j = 0; j < n; j++)
        {
            if (distA[j].HasValue && distB[j].HasValue)
            {
                dst = Math.Max(distA[j].Value, distB[j].Value);
                if (dst < min)
                {
                    min = dst;
                    result = j;
                }
            }
        }

        return result;
    }
    #endregion


    // 785. Is Graph Bipartite?
    // There is an undirected graph with n nodes, where each node is numbered between 0 and n - 1.
    // You are given a 2D array graph, where graph[u] is an array of nodes that node u is adjacent to.
    // More formally, for each v in graph[u], there is an undirected edge between node u and node v.
    // The graph has the following properties:
    // - There are no self-edges (graph[u] does not contain u).
    // - There are no parallel edges (graph[u] does not contain duplicate values).
    // - If v is in graph[u], then u is in graph[v] (the graph is undirected).
    // - The graph may not be connected, meaning there may be two nodes u and v such that there is no path between them.
    // A graph is bipartite if the nodes can be partitioned into two independent sets A and B such that every edge in the graph connects a node in set A and a node in set B.
    // Return true if and only if it is bipartite.
    #region 785. Is Graph Bipartite?
    // Идея: идем по вершинам и добавляем из поочередно в две разные кучи.
    // Если встречаем вершину, которая уже есть в другой куче, значит граф не двудольный
    // В глобальном цикле пропускаем уже обработанные вершины
    // TODO: идея для улучшения - красить вершины в два цвета, а не хранить кучи. Тогда можно будет обойтись без HashSet и использовать массив bool?[n] с тремя состояниями
    public bool IsBipartite(int[][] graph)
    {
        var n = graph.Length;
        var first = new HashSet<int>();
        var second = new HashSet<int>();
        for (int i = 0; i < n; i++)
        {
            if (first.Contains(i) || second.Contains(i)) continue;
            if (!dfs(i, true))
            {
                return false;
            }
        }
        return true;

        bool dfs(int a, bool isFirst)
        {
            var currHeap = isFirst ? first : second;
            var nextHeap = isFirst ? second : first;
            if (nextHeap.Contains(a)) return false; // вершина уже есть в другой куче, значит граф не двудольный
            currHeap.Add(a);
            if (graph[a] is not null && graph[a].Length > 0)
            {
                foreach (var b in graph[a])
                {
                    if (!nextHeap.Contains(b) && !dfs(b, !isFirst)) return false;
                }
            }

            return true;
        }
    }
    #endregion

    // 886. Possible Bipartition
    // We want to split a group of n people (labeled from 1 to n) into two groups of any size.
    // Each person may dislike some other people, and they should not go into the same group.
    // Given the integer n and the array dislikes where dislikes[i] = [ai, bi] indicates that the person labeled ai does not like the person labeled bi,
    // return true if it is possible to split everyone into two groups in this way.
    #region 886. Possible Bipartition
    public bool PossibleBipartition(int n, int[][] dislikes)
    {
        var adj = new List<int>[n];
        foreach (var e in dislikes)
        {
            var a = e[0] - 1;
            var b = e[1] - 1;
            if (adj[a] is null) adj[a] = new List<int>();
            if (adj[b] is null) adj[b] = new List<int>();
            adj[a].Add(b);
            adj[b].Add(a);
        }

        var group = new bool?[n]; // первая группа - true, вторая группа - false, null - не распределена
        for (int i = 0; i < n; i++)
        {
            if (group[i].HasValue) continue;
            if (!dfs(i, true)) return false;
        }

        return true;

        bool dfs(int a, bool isFirst)
        {
            if (group[a].HasValue) return group[a] == isFirst;

            group[a] = isFirst;
            if (adj[a] is null) return true;

            foreach (var b in adj[a])
            {
                if (group[b].HasValue && group[b] != isFirst) continue;
                if (!dfs(b, !isFirst)) return false;
            }

            return true;
        }
    }
    #endregion

    // 2204. Distance to a Cycle in Undirected Graph
    // You are given a positive integer n representing the number of nodes in a connected undirected graph containing exactly one cycle.
    // The nodes are numbered from 0 to n - 1 (inclusive).
    // You are also given a 2D integer array edges, where edges[i] = [node1i, node2i] denotes that there is a bidirectional edge connecting node1i and node2i in the graph.
    // The distance between two nodes a and b is defined to be the minimum number of edges that are needed to go from a to b.
    // Return an integer array answer of size n, where answer[i] is the minimum distance between the ith node and any node in the cycle.
    // Граф содержит ровно один цикл, нужно найти расстояние от всех вершин до этого цигла.
    #region 2204. Distance to a Cycle in Undirected Graph
    // Iterative, BFS, optimal
    // Идея: сначала последовательно удаляем листья (считаем степени вершин в массиве degree), после этого в degree все вершины будут 0, кроме вершин цикла
    // После этого запускаем BFS из вершин цикла
    public int[] DistanceToCycle(int n, int[][] edges)
    {
        var adj = new List<int>[n];
        foreach (var e in edges)
        {
            var a = e[0];
            var b = e[1];
            if (adj[a] is null) adj[a] = new List<int>();
            if (adj[b] is null) adj[b] = new List<int>();
            adj[a].Add(b);
            adj[b].Add(a);
        }
        var degree = new int[n];
        var queue = new Queue<int>();
        for (int i = 0; i < n; i++)
        {
            degree[i] = adj[i] is null ? 0 : adj[i].Count;
            if (degree[i] == 1) queue.Enqueue(i); // Добавляем в очередь только листья
        }
        // Удаляем листья
        while (queue.Count > 0)
        {
            var a = queue.Dequeue();
            degree[a] = 0;
            if (adj[a] is null) continue;
            foreach (var b in adj[a])
            {
                if (degree[b] > 0) degree[b]--;
                if (degree[b] == 1) queue.Enqueue(b); // Нашли лист
            }
        }
        // BFS
        var result = new int[n];
        for (int i = 0; i < n; i++)
        {
            if (degree[i] > 0)
            {
                queue.Enqueue(i); // Добавляем в очередь только элементы цикла
                result[i] = 0;
            }
            else
            {
                result[i] = -1;
            }
        }

        while (queue.Count > 0)
        {
            var a = queue.Dequeue();
            if (adj[a] is null) continue;
            foreach (var b in adj[a])
            {
                if (result[b] < 0)
                {
                    result[b] = result[a] + 1;
                    queue.Enqueue(b);
                }
            }
        }

        return result;
    }

    // Recursive
    // Идея: сначала находим цикл, потом от вершин цикла dfs
    public int[] DistanceToCycle_Recursive(int n, int[][] edges)
    {
        var adj = new List<int>[n];
        foreach (var e in edges)
        {
            var a = e[0];
            var b = e[1];
            if (adj[a] is null) adj[a] = new List<int>();
            if (adj[b] is null) adj[b] = new List<int>();
            adj[a].Add(b);
            adj[b].Add(a);
        }
        var dist = new int[n];
        for (int i = 0; i < n; i++)
        {
            dist[i] = -1;
        }

        detectCycle(0, -1);

        for (int i = 0; i < n; i++)
        {
            if (dist[i] == 0)
            {
                dfs(i, 0);
            }
        }

        return dist;

        void dfs(int a, int dst)
        {
            if (dist[a] < 0)
            {
                dist[a] = dst;
            }

            if (adj[a] is null) return;

            foreach (var b in adj[a])
            {
                if (dist[b] < 0)
                {
                    dfs(b, dst + 1);
                }
            }
        }

        int detectCycle(int a, int prev) // после этого вершины, которые принадлежат циклу, будут иметь dist = 0, остальные - dist = -1
        {
            if (dist[a] >= 0) return a;
            if (adj[a] is null) return -1;
            dist[a] = 0;

            foreach (var b in adj[a])
            {
                if (b != prev)
                {
                    var node = detectCycle(b, a);
                    if (node >= 0)
                    {
                        if (node == a)
                        {
                            return -1;
                        }
                        else
                        {
                            return node;
                        }
                    }
                }
            }
            dist[a] = -1;
            return -1;
        }
    }
    #endregion


    // 1438. Longest Continuous Subarray With Absolute Diff Less Than or Equal to Limit
    // You are given an array of integers nums and an integer limit.
    // Return the size of the longest non-empty subarray such that the absolute difference between every pair of elements in this subarray is less than or equal to limit.
    // Two pointers, sliding window, monotonic queue
    #region 1438. Longest Continuous Subarray With Absolute Diff Less Than or Equal to Limit
    public int LongestSubarray(int[] nums, int limit)
    {
        var n = nums.Length;
        var result = 1;
        var minQ = new LinkedList<int>();
        var maxQ = new LinkedList<int>();
        minQ.AddFirst(0);
        maxQ.AddFirst(0);
        var l = 0;
        for (int r = 1; r < n; r++)
        {
            while (maxQ.Count > 0 && nums[maxQ.Last.Value] <= nums[r])
            {
                maxQ.RemoveLast();
            }
            while (minQ.Count > 0 && nums[minQ.Last.Value] >= nums[r])
            {
                minQ.RemoveLast();
            }
            maxQ.AddLast(r);
            minQ.AddLast(r);

            var diff = nums[maxQ.First.Value] - nums[minQ.First.Value];
            while (l <= r && diff > limit)
            {
                l++;
                while (maxQ.Count > 0 && maxQ.First.Value < l)
                {
                    maxQ.RemoveFirst();
                }
                while (minQ.Count > 0 && minQ.First.Value < l)
                {
                    minQ.RemoveFirst();
                }
                diff = nums[maxQ.First.Value] - nums[minQ.First.Value];
            }

            result = Math.Max(result, r - l + 1);
        }

        return result;
    }
    #endregion

    // 2762. Continuous Subarrays
    // You are given a 0-indexed integer array nums. A subarray of nums is called continuous if:
    // - Let i, i + 1, ..., j be the indices in the subarray. Then, for each pair of indices i <= i1, i2 <= j, 0 <= |nums[i1] - nums[i2]| <= 2.
    // Return the total number of continuous subarrays.
    // A subarray is a contiguous non-empty sequence of elements within an array.
    #region 2762. Continuous Subarrays
    public long ContinuousSubarrays(int[] nums)
    {
        var n = nums.Length;
        var maxQ = new LinkedList<int>();
        var minQ = new LinkedList<int>();
        var l = 0;
        long result = 0;
        for (int r = 0; r < n; r++)
        {
            while (maxQ.Count > 0 && nums[maxQ.Last.Value] <= nums[r]) maxQ.RemoveLast();
            while (minQ.Count > 0 && nums[minQ.Last.Value] >= nums[r]) minQ.RemoveLast();
            maxQ.AddLast(r);
            minQ.AddLast(r);
            var diff = nums[maxQ.First.Value] - nums[minQ.First.Value];
            while (l < r && diff > 2)
            {
                l++;
                while (maxQ.Count > 0 && maxQ.First.Value < l) maxQ.RemoveFirst();
                while (minQ.Count > 0 && minQ.First.Value < l) minQ.RemoveFirst();
                diff = nums[maxQ.First.Value] - nums[minQ.First.Value];
            }

            result += r - l + 1; // Вот тут неочевидно, но смысл в том, что вместе с новым элементом r,
                                 // мы можем образовать r-l+1 новых подмассивов, которые заканчиваются на r.
                                 // Например, если l=2 и r=4, то новые подмассивы: [nums[2], nums[3], nums[4]], [nums[3], nums[4]], [nums[4]]
        }

        return result;
    }
    #endregion

    // 3589. Count Prime-Gap Balanced Subarrays
    // You are given an integer array nums and an integer k.
    // A subarray is called prime-gap balanced if:
    // - It contains at least two prime numbers, and
    // - The difference between the maximum and minimum prime numbers in that subarray is less than or equal to k.
    // Return the count of prime-gap balanced subarrays in nums.
    // Note:
    // - A subarray is a contiguous non-empty sequence of elements within an array.
    // - A prime number is a natural number greater than 1 with only two factors, 1 and itself.
    // Monotonic queue, two pointers
    #region 3589. Count Prime-Gap Balanced Subarrays
    public int PrimeSubarray(int[] nums, int k)
    {
        var n = nums.Length;
        var prime = new HashSet<int>();
        var notPrime = new HashSet<int>();
        var maxQ = new LinkedList<int>();
        var minQ = new LinkedList<int>();

        var l = 0;
        var result = 0;
        var prevPrimeI = -1;
        var lastPrimeI = -1;
        for (int r = 0; r < n; r++)
        {
            if (isPrimeNumber(nums[r]))
            {
                while (maxQ.Count > 0 && nums[maxQ.Last.Value] <= nums[r]) maxQ.RemoveLast();
                while (minQ.Count > 0 && nums[minQ.Last.Value] >= nums[r]) minQ.RemoveLast();
                maxQ.AddLast(r);
                minQ.AddLast(r);
                prevPrimeI = lastPrimeI;
                lastPrimeI = r;

                while (nums[maxQ.First.Value] - nums[minQ.First.Value] > k)
                {
                    l++;
                    while (maxQ.Count > 0 && maxQ.First.Value < l) maxQ.RemoveFirst();
                    while (minQ.Count > 0 && minQ.First.Value < l) minQ.RemoveFirst();
                }
            }

            // Если последнее lastPrimeI и предпоследнее prevPrimeI простые числа в окне [l, r], то окно валидно
            // Поскольку lastPrimeI гарантировано prevPrimeI < lastPrimeI <= r, то нужно проверить только prevPrimeI
            if (prevPrimeI >= l) 
            {
                result += prevPrimeI - l + 1;
            }
        }
        return result;

        bool isPrimeNumber(int number)
        {
            if (prime.Contains(number)) return true;
            if (notPrime.Contains(number)) return false;
            if (number <= 1) return false;
            if (number == 2) return true;
            for (int div = 2; div * div <= number; div++)
            {
                if (number % div == 0)
                {
                    notPrime.Add(number);
                    return false;
                }
            }
            prime.Add(number);
            return true;
        }
    }

    // Предыдущее решение такое же, только более чистое, но его сложнее читать
    // В этом решений более понятен смысл
    public int PrimeSubarray_firstSubmit(int[] nums, int k)
    {
        var n = nums.Length;
        var prime = new HashSet<int>();
        var notPrime = new HashSet<int>();

        var maxQ = new LinkedList<int>();
        var minQ = new LinkedList<int>();
        var l = 0;
        var primeCount = 0;
        var result = 0;
        var lastP = -1;
        var prevP = -1;
        for (int r = 0; r < n; r++)
        {
            if (isPrime(nums[r]))
            {
                while (maxQ.Count > 0 && nums[maxQ.Last.Value] <= nums[r]) maxQ.RemoveLast();
                while (minQ.Count > 0 && nums[minQ.Last.Value] >= nums[r]) minQ.RemoveLast();
                maxQ.AddLast(r);
                minQ.AddLast(r);
                primeCount++;
                prevP = lastP;
                lastP = r;
            }

            if (primeCount >= 2)
            {
                var gap = nums[maxQ.First.Value] - nums[minQ.First.Value];
                while (l < r && gap > k && primeCount >= 2)
                {
                    if (isPrime(nums[l]))
                    {
                        primeCount--;
                    }
                    l++;
                    while (maxQ.Count > 0 && maxQ.First.Value < l) maxQ.RemoveFirst();
                    while (minQ.Count > 0 && minQ.First.Value < l) minQ.RemoveFirst();
                    gap = nums[maxQ.First.Value] - nums[minQ.First.Value];
                }

                if (primeCount >= 2 && gap <= k)
                {
                    result += prevP - l + 1;
                }
            }
        }
        return result;

        bool isPrime(int nn)
        {
            if (prime.Contains(nn)) return true;
            if (notPrime.Contains(nn)) return false;
            if (nn <= 1) return false;
            if (nn == 2) return true;
            for (int jj = 2; jj * jj <= nn; jj++)
            {
                if (nn % jj == 0)
                {
                    notPrime.Add(nn);
                    return false;
                }
            }
            prime.Add(nn);
            return true;
        }
    }
    #endregion

    // 2944. Minimum Number of Coins for Fruits
    // You are given an 0-indexed integer array prices where prices[i] denotes the number of coins needed to purchase the (i + 1)th fruit.
    // The fruit market has the following reward for each fruit:
    // - If you purchase the (i + 1)th fruit at prices[i] coins, you can get any number of the next i fruits for free.
    // Note that even if you can take fruit j for free, you can still purchase it for prices[j - 1] coins to receive its reward.
    // Return the minimum number of coins needed to acquire all the fruits.
    // DP + monotonic queue, O(n)
    #region 2944. Minimum Number of Coins for Fruits
    // OPTIMAL, monotonic queue + DP, O(n)
    public int MinimumCoins(int[] prices)
    {
        var n = prices.Length;
        var dp = new int[n + 1];
        //for (int i = 0; i <= n; i++) dp[i] = int.MaxValue; // Это не обязательно, т.к. мы dp, которые мы используем всегда уже будут вычислены
        //dp[n] = 0;
        var minQ = new LinkedList<int>();
        minQ.AddLast(n);
        for (int i = n - 1; i >= 0; i--)
        {
            var maxI = Math.Min(n, i + i + 2);
            while (minQ.Count > 0 && minQ.First.Value > maxI)
            {
                minQ.RemoveFirst();
            }
            dp[i] = prices[i] + dp[minQ.First.Value];
            while (minQ.Count > 0 && dp[minQ.Last.Value] >= dp[i])
            {
                minQ.RemoveLast();
            }
            minQ.AddLast(i);
        }

        return dp[0];
    }

    // TODO: NOT OPTIMAL, реализовать monotonic queue решение. Идея: двигаться справа налево, сужая границы очереди minQ
    public int MinimumCoins_recursiveDP(int[] prices)
    {
        var n = prices.Length;
        var dp = new int?[n];

        return dfs(0);

        int dfs(int i)
        {
            if (i >= n || i < 0) return 0;
            if (dp[i].HasValue) return dp[i].Value;
            if (i == n - 1) return prices[i];
            var min = int.MaxValue;
            for (int j = 1; j <= i + 2 && i + j <= n; j++)
            {
                min = Math.Min(min, dfs(i + j));
            }
            dp[i] = prices[i] + min;
            return dp[i].Value;
        }
    }
    #endregion

    // 
    #region
    #endregion

    // 1696. Jump Game VI
    // You are given a 0-indexed integer array nums and an integer k.
    // You are initially standing at index 0. In one move, you can jump at most k steps forward without going outside the boundaries of the array.
    // That is, you can jump from index i to any index in the range [i + 1, min(n - 1, i + k)] inclusive.
    // You want to reach the last index of the array (index n - 1). Your score is the sum of all nums[j] for each index j you visited in the array.
    // Return the maximum score you can get.
    // DP + monotonic queue, O(n)
    #region 1696. Jump Game VI
    // Идея: вместо того, чтобы для каждой позиции i вычислять дальнейший оптимальный путь
    // вычисляем оптимальный путь с конца, и храним результаты в очереди maxQ, убирая из нее по пути индексы, которые уже вышли из диапазона
    public int MaxResult(int[] nums, int k)
    {
        var n = nums.Length;
        var dp = new int[n];
        dp[0] = nums[0];
        var maxQ = new LinkedList<int>();
        maxQ.AddLast(0);
        for (int i = 1; i < n; i++)
        {
            var minI = Math.Max(0, i - k);
            while (maxQ.Count > 0 && maxQ.First.Value < minI)
            {
                maxQ.RemoveFirst();
            }

            dp[i] = nums[i] + dp[maxQ.First.Value];
            while (maxQ.Count > 0 && dp[maxQ.Last.Value] <= dp[i])
            {
                maxQ.RemoveLast();
            }
            maxQ.AddLast(i);
        }

        return dp[n - 1];
    }

    // Это очевидное DP решение, но оно не проходит по времени, т.к. на каждом шаге мы вычисляемя все дальнейшие пути, и берем оптимальный.
    // То есть, задача: оптимизаровать поиск оптимального пути, чтобы не вычислять все возможные варианты.
    // public int MaxResult(int[] nums, int k)
    // {
    //     var n = nums.Length;
    //     var dp = new int?[n];

    //     return dfs(0);

    //     int dfs(int i)
    //     {
    //         if (i >= n || i < 0) return int.MinValue;
    //         if (i == n - 1) return nums[n - 1];
    //         if (dp[i].HasValue) return dp[i].Value;
    //         var max = int.MinValue;
    //         for (int j = 1; j <= k && i + j < n; j++)
    //         {
    //             max = Math.Max(max, dfs(i + j));
    //         }

    //         dp[i] = nums[i] + max;
    //         return dp[i].Value;
    //     }
    // }
    #endregion

    // 2398. Maximum Number of Robots Within Budget
    // You have n robots. You are given two 0-indexed integer arrays, chargeTimes and runningCosts, both of length n.
    // The ith robot costs chargeTimes[i] units to charge and costs runningCosts[i] units to run. You are also given an integer budget.
    // The total cost of running k chosen robots is equal to max(chargeTimes) + k * sum(runningCosts),
    // where max(chargeTimes) is the largest charge cost among the k robots and sum(runningCosts) is the sum of running costs among the k robots.
    // Return the maximum number of consecutive robots you can run such that the total cost does not exceed budget.
    // Monotonic queue, two pointers, sliding window
    // HARD
    #region 2398. Maximum Number of Robots Within Budget
    // Идея: monotonic queue используем, чтобы не вычислять каждый раз максимум, а сумму обслуживаем по мере продвижения.
    public int MaximumRobots(int[] chargeTimes, int[] runningCosts, long budget)
    {
        var n = chargeTimes.Length;
        var maxQ = new LinkedList<int>();
        var l = 0;
        long sum = 0;
        long result = 0;
        for (int r = 0; r < n; r++)
        {
            sum += runningCosts[r];
            while (maxQ.Count > 0 && chargeTimes[maxQ.Last.Value] <= chargeTimes[r]) maxQ.RemoveLast();
            maxQ.AddLast(r);

            var k = r - l + 1;
            while (l < r && chargeTimes[maxQ.First.Value] + (k * sum) > budget)
            {
                sum -= runningCosts[l];
                l++;
                k = r - l + 1;
                while (maxQ.Count > 0 && maxQ.First.Value < l) maxQ.RemoveFirst();
            }
            var robots = chargeTimes[maxQ.First.Value] + (k * sum) > budget ? 0 : k; // После сжатия окна (когда у нас один робот при l==r) оно все еще может быть невалидным, в этом 0
            result = Math.Max(result, robots);
        }

        return (int)result;
    }
    #endregion

    // 1499. Max Value of Equation
    // You are given an array points containing the coordinates of points on a 2D plane, sorted by the x-values,
    // where points[i] = [xi, yi] such that xi < xj for all 1 <= i < j <= points.length.
    // You are also given an integer k.
    // Return the maximum value of the equation yi + yj + |xi - xj| where |xi - xj| <= k and 1 <= i < j <= points.length.
    // It is guaranteed that there exists at least one pair of points that satisfy the constraint |xi - xj| <= k.
    // Monotonic queue, two pointers, sliding window
    // HARD
    #region 1499. Max Value of Equation
    // Идея: нам нужно обеспечить условие, что i < j
    // Поэтому порядок действий такой:
    // - сначала приводим диапазон в соответствие с новой точкой j
    // - потом вычисляем формулу для j и текущего максимального i
    // - добавляем j в очередь
    public int FindMaxValueOfEquation(int[][] points, int k)
    {
        var n = points.Length;
        var maxQ = new LinkedList<int>();
        maxQ.AddLast(0);
        var result = int.MinValue;
        for (var j = 1; j < n; j++)
        {
            while (maxQ.Count > 0 && Math.Abs(points[maxQ.First.Value][0] - points[j][0]) > k)
            {
                maxQ.RemoveFirst();
            }

            if (maxQ.Count > 0)
            {
                var xi = points[maxQ.First.Value][0];
                var yi = points[maxQ.First.Value][1];
                var xj = points[j][0];
                var yj = points[j][1];
                //var formula = yi + yj + Math.Abs(xi - xj);
                // Так как xi < xj, то Math.Abs(xi - xj) = xj - xi
                var formula = yi + yj + xj - xi;
                result = Math.Max(result, formula);
            }

            var maxJ = points[j][1] - points[j][0];
            while (maxQ.Count > 0 && points[maxQ.Last.Value][1] - points[maxQ.Last.Value][0] <= maxJ)
            {
                maxQ.RemoveLast();
            }
            maxQ.AddLast(j);
        }

        return result;
    }
    #endregion

    // 1425. Constrained Subsequence Sum
    // Given an integer array nums and an integer k, return the maximum sum of a non-empty subsequence of that array
    // such that for every two consecutive integers in the subsequence, nums[i] and nums[j], where i < j, the condition j - i <= k is satisfied.
    // A subsequence of an array is obtained by deleting some number of elements (can be zero) from the array,
    // leaving the remaining elements in their original order.
    // Monotonic queue, two pointers, sliding window, DP?
    // HARD
    #region 1425. Constrained Subsequence Sum
    public int ConstrainedSubsetSum(int[] nums, int k)
    {
        var n = nums.Length;
        var dp = new int[n];
        var maxQ = new LinkedList<int>();
        var result = int.MinValue;
        for (int j = 0; j < n; j++)
        {
            while (maxQ.Count > 0 && j - maxQ.First.Value > k) maxQ.RemoveFirst();

            dp[j] = nums[j];
            if (maxQ.Count > 0)
            {
                var i = maxQ.First.Value;
                dp[j] = Math.Max(dp[j], dp[i] + nums[j]);
            }
            while (maxQ.Count > 0 && dp[maxQ.Last.Value] <= dp[j]) maxQ.RemoveLast();
            maxQ.AddLast(j);
            result = Math.Max(result, dp[j]);
        }

        return result;
    }
    #endregion

    // 862. Shortest Subarray with Sum at Least K
    // Given an integer array nums and an integer k, return the length of the shortest non-empty subarray of nums with a sum of at least k.
    // If there is no such subarray, return -1.
    // A subarray is a contiguous part of an array.
    // Monotonic queue, prefix sum
    // HARD
    #region 862. Shortest Subarray with Sum at Least K
    public int ShortestSubarray(int[] nums, int k)
    {
        var n = nums.Length;
        var result = int.MaxValue;
        var sum = new long[n + 1];
        var minQ = new LinkedList<int>();
        minQ.AddLast(0);
        for (var r = 1; r <= n; r++)
        {
            sum[r] = sum[r - 1] + nums[r - 1];

            while (minQ.Count > 0 && sum[r] <= sum[minQ.Last.Value])
            {
                minQ.RemoveLast();
            }
            minQ.AddLast(r);

            while (minQ.Count > 0 && sum[r] - sum[minQ.First.Value] >= k)
            {
                result = Math.Min(result, r - minQ.First.Value);
                minQ.RemoveFirst();
            }

        }

        return result == int.MaxValue ? -1 : result;
    }
    #endregion

    // 918. Maximum Sum Circular Subarray
    // Given a circular integer array nums of length n, return the maximum possible sum of a non-empty subarray of nums.
    // A circular array means the end of the array connects to the beginning of the array. Formally, the next element of nums[i] is nums[(i + 1) % n] and the previous element of nums[i] is nums[(i - 1 + n) % n].
    // A subarray may only include each element of the fixed buffer nums at most once. Formally, for a subarray nums[i], nums[i + 1], ..., nums[j], there does not exist i <= k1, k2 <= j with k1 % n == k2 % n.
    #region 918. Maximum Sum Circular Subarray
    // Monotonic queue, prefix sum
    // TODO: другая идея: Kadane's algorithm, но нужно вычислить максимальный подмассив и минимальный подмассив, затем вычесть одно из другого.
    public int MaxSubarraySumCircular(int[] nums)
    {
        var n = nums.Length;
        var sum = new int[n + n + 1];
        sum[0] = 0;
        for (int i = 1; i <= n + n; i++)
        {
            sum[i] = sum[i - 1] + nums[i % n];
        }

        var minQ = new LinkedList<int>();
        minQ.AddLast(0);
        var result = int.MinValue;
        for (int i = 1; i <= n + n; i++)
        {
            while (minQ.Count > 0 && i - minQ.First.Value > n)
            {
                minQ.RemoveFirst();
            }
            if (minQ.First.Value < i)
            {
                result = Math.Max(result, sum[i] - sum[minQ.First.Value]);
            }
            while (minQ.Count > 0 && sum[minQ.Last.Value] >= sum[i])
            {
                minQ.RemoveLast();
            }
            minQ.AddLast(i);
        }

        return result;
    }
    #endregion

    // 3420. Count Non-Decreasing Subarrays After K Operations
    // You are given an array nums of n integers and an integer k.
    // For each subarray of nums, you can apply up to k operations on it. In each operation, you increment any element of the subarray by 1.
    // Note that each subarray is considered independently, meaning changes made to one subarray do not persist to another.
    // Return the number of subarrays that you can make non-decreasing ​​​​​after performing at most k operations.
    // An array is said to be non-decreasing if each element is greater than or equal to its previous element, if it exists.
    // Monotonic queue, two pointers, sliding window
    // HARD
    #region 3420. Count Non-Decreasing Subarrays After K Operations
    // Скорее всего не оптимально. Другая идея: идти справа налево
    public long CountNonDecreasingSubarrays(int[] nums, int k)
    {
        var n = nums.Length;
        var maxQ = new LinkedList<int>();
        long result = 0;
        var l = 0;
        long count = 0;
        for (int r = 0; r < n; r++)
        {
            while (maxQ.Count > 0 && nums[maxQ.Last.Value] <= nums[r]) maxQ.RemoveLast();
            maxQ.AddLast(r);
            count += nums[maxQ.First.Value] - nums[r];
            while (count > k)
            {
                l++;
                while (maxQ.Count > 0 && maxQ.First.Value < l) maxQ.RemoveFirst();
                count = 0;
                var maxL = int.MinValue;
                // this needs optimization probably
                for (int i = l; i <= r; i++)
                {
                    if (nums[i] > maxL)
                    {
                        maxL = nums[i];
                    }
                    else
                    {
                        count += maxL - nums[i];
                    }
                }
            }

            result += r - l + 1;
        }

        return result;
    }
    #endregion

    // 2467. Most Profitable Path in a Tree
    // There is an undirected tree with n nodes labeled from 0 to n - 1, rooted at node 0.
    // You are given a 2D integer array edges of length n - 1 where edges[i] = [ai, bi] indicates that there is an edge between nodes ai and bi in the tree.
    // At every node i, there is a gate. You are also given an array of even integers amount, where amount[i] represents:
    // - the price needed to open the gate at node i, if amount[i] is negative, or,
    // - the cash reward obtained on opening the gate at node i, otherwise.
    // The game goes on as follows:
    // - Initially, Alice is at node 0 and Bob is at node bob.
    // - At every second, Alice and Bob each move to an adjacent node. Alice moves towards some leaf node, while Bob moves towards node 0.
    // - For every node along their path, Alice and Bob either spend money to open the gate at that node, or accept the reward. Note that:
    //     - If the gate is already open, no price will be required, nor will there be any cash reward.
    //     - If Alice and Bob reach the node simultaneously, they share the price/reward for opening the gate there.
    //       In other words, if the price to open the gate is c, then both Alice and Bob pay c / 2 each.
    //       Similarly, if the reward at the gate is c, both of them receive c / 2 each.
    // - If Alice reaches a leaf node, she stops moving. Similarly, if Bob reaches node 0, he stops moving.
    //   Note that these events are independent of each other.
    // Return the maximum net income Alice can have if she travels towards the optimal leaf node.

    #region 2467. Most Profitable Path in a Tree
    public int MostProfitablePath(int[][] edges, int bob, int[] amount)
    {
        var n = amount.Length;
        var adj = new List<int>[n];
        foreach (var e in edges)
        {
            var a = e[0];
            var b = e[1];
            if (adj[a] is null) adj[a] = new List<int>();
            if (adj[b] is null) adj[b] = new List<int>();
            adj[a].Add(b);
            adj[b].Add(a);
        }
        var parent = new int[n];
        var parentStack = new Stack<(int, int)>();
        parentStack.Push((0, 0));
        while (parentStack.Count > 0)
        {
            var (node, p) = parentStack.Pop();
            parent[node] = p;
            if (adj[node] is null) continue;
            foreach (var ch in adj[node])
            {
                if (ch != p)
                {
                    parentStack.Push((ch, node));
                }
            }
        }

        var visited = new bool[n];
        var queue = new Queue<(int, int)>();
        queue.Enqueue((0, 0));
        var nodeB = bob;
        var result = int.MinValue;
        while (queue.Count > 0)
        {
            var sn = queue.Count;
            for (int i = 0; i < sn; i++)
            {
                var (nodeA, amountA) = queue.Dequeue();
                var newAmountA = amountA;
                if (!visited[nodeA])
                {
                    newAmountA += nodeA == nodeB ? amount[nodeA] / 2 : amount[nodeA];
                }

                var added = false;
                if (adj[nodeA] is not null)
                {
                    foreach (var nextA in adj[nodeA])
                    {
                        if (nextA != parent[nodeA])
                        {
                            added = true;
                            queue.Enqueue((nextA, newAmountA));
                        }
                    }
                }

                if (!added)
                {
                    result = Math.Max(result, newAmountA);
                }
            }
            visited[nodeB] = true;
            nodeB = parent[nodeB];
        }

        return result;
    }
    #endregion

    // 1031. Maximum Sum of Two Non-Overlapping Subarrays
    // Given an integer array nums and two integers firstLen and secondLen,
    // return the maximum sum of elements in two non-overlapping subarrays with lengths firstLen and secondLen.
    // The array with length firstLen could occur before or after the array with length secondLen, but they have to be non-overlapping.
    // A subarray is a contiguous part of an array.
    #region 1031. Maximum Sum of Two Non-Overlapping Subarrays
    // TODO: not optimal
    public int MaxSumTwoNoOverlap(int[] nums, int firstLen, int secondLen)
    {
        var n = nums.Length;
        var queue1 = new List<(int l, int r, int sum)>();
        var queue2 = new List<(int l, int r, int sum)>();
        var l1 = 0;
        var l2 = 0;
        var sum1 = 0;
        var sum2 = 0;
        for (int r = 0; r < n; r++)
        {
            sum1 += nums[r];
            sum2 += nums[r];

            if (r - l1 + 1 == firstLen)
            {
                queue1.Add((l1, r, sum1));
                sum1 -= nums[l1];
                l1++;
            }

            if (r - l2 + 1 == secondLen)
            {
                queue2.Add((l2, r, sum2));
                sum2 -= nums[l2];
                l2++;
            }
        }

        var result = -1;
        foreach (var q1 in queue1)
        {
            foreach (var q2 in queue2)
            {
                if (q2.r < q1.l || q1.r < q2.l)
                {
                    result = Math.Max(result, q1.sum + q2.sum);
                }
            }
        }

        return result;
    }
    #endregion

    // 2140. Solving Questions With Brainpower
    // You are given a 0-indexed 2D integer array questions where questions[i] = [pointsi, brainpoweri].
    // The array describes the questions of an exam, where you have to process the questions in order (i.e., starting from question 0)
    // and make a decision whether to solve or skip each question.
    // Solving question i will earn you pointsi points but you will be unable to solve each of the next brainpoweri questions.
    // If you skip question i, you get to make the decision on the next question.
    // For example, given questions = [[3, 2], [4, 3], [4, 4], [2, 5]]:
    // - If question 0 is solved, you will earn 3 points but you will be unable to solve questions 1 and 2.
    // - If instead, question 0 is skipped and question 1 is solved, you will earn 4 points but you will be unable to solve questions 2 and 3.
    // Return the maximum points you can earn for the exam.
    #region 2140. Solving Questions With Brainpower
    public long MostPoints(int[][] questions)
    {
        var n = questions.Length;
        var dp = new long[n];

        for (int i = n - 1; i >= 0; i--)
        {
            long res = questions[i][0];
            if (i + questions[i][1] + 1 < n) res += dp[i + questions[i][1] + 1];
            if (i < n - 1) res = Math.Max(res, dp[i + 1]);
            dp[i] = res;
        }

        return dp[0];
    }

    public long MostPoints_recursive(int[][] questions)
    {
        var n = questions.Length;
        var dp = new long?[n];
        return dfs(0);

        long dfs(int i)
        {
            if (i >= n) return 0;
            if (dp[i].HasValue) return dp[i].Value;

            long result = questions[i][0] + dfs(i + questions[i][1] + 1);
            result = Math.Max(result, dfs(i + 1));

            dp[i] = result;
            return result;
        }
    }
    #endregion

    // 2131. Longest Palindrome by Concatenating Two Letter Words
    // You are given an array of strings words. Each element of words consists of two lowercase English letters.
    // Create the longest possible palindrome by selecting some elements from words and concatenating them in any order. Each element can be selected at most once.
    // Return the length of the longest palindrome that you can create. If it is impossible to create any palindrome, return 0.
    // A palindrome is a string that reads the same forward and backward.
    #region 2131. Longest Palindrome by Concatenating Two Letter Words
    // TODO: Вместо словаря можно использовать int[26, 26]
    public int LongestPalindrome(string[] words)
    {
        var fq = new Dictionary<(char a, char b), int>();
        foreach (var w in words)
        {
            var a = w[0];
            var b = w[1];
            if (!fq.ContainsKey((a, b)))
            {
                fq[(a, b)] = 1;
            }
            else
            {
                fq[(a, b)]++;
            }
        }

        var result = 0;
        var addOne = 0;
        foreach (var (a, b) in fq.Keys)
        {
            if (fq[(a, b)] == 0) continue;
            if (a != b)
            {
                if (fq.ContainsKey((b, a)))
                {
                    var len = Math.Min(fq[(a, b)], fq[(b, a)]);
                    result += 4 * len;
                    fq[(b, a)] = 0;
                }
            }
            else
            {
                if (addOne == 0)
                {
                    addOne += fq[(a, a)] % 2;
                }

                result += 2 * (fq[(a, a)] - fq[(a, a)] % 2);
            }

            fq[(a, b)] = 0;
        }
        return result + 2 * addOne;
    }
    #endregion

    // 1094. Car Pooling
    // There is a car with capacity empty seats. The vehicle only drives east (i.e., it cannot turn around and drive west).
    // You are given the integer capacity and an array trips where trips[i] = [numPassengersi, fromi, toi]
    // indicates that the ith trip has numPassengersi passengers and the locations to pick them up and drop them off are fromi and toi respectively.
    // The locations are given as the number of kilometers due east from the car's initial location.
    // Passengers are dropped off before new passengers are picked up at the same location.
    // At every point along the route, the total number of passengers in the car must not exceed capacity.
    // Return true if it is possible to pick up and drop off all passengers for all the given trips, or false otherwise.
    #region 1094. Car Pooling
    // Not canonical solution, but same complexity
    public bool CarPooling(int[][] trips, int capacity)
    {
        var n = 0;
        foreach (var t in trips)
        {
            n = Math.Max(n, t[2]);
        }
        n++;
        var dst = new int[n];
        foreach (var t in trips)
        {
            for (int i = t[1]; i < t[2]; i++)
            {
                dst[i] += t[0];
            }
        }

        for (int i = 0; i < n; i++)
        {
            if (dst[i] > capacity) return false;
        }

        return true;
    }

    // Not optimal
    public bool CarPooling_heap(int[][] trips, int capacity)
    {
        var heap = new PriorityQueue<int[], int>();
        foreach (var t in trips)
        {
            heap.Enqueue(t, t[1]);
        }

        var p = new int[] { 0, 0, 0 };
        while (heap.Count > 0)
        {
            var t = heap.Dequeue();
            if (t[0] > capacity || p[0] > capacity) return false;
            if (p[2] > t[1])
            {
                var a = p[1];
                var b = t[1];
                var c = Math.Min(p[2], t[2]);
                var d = Math.Max(p[2], t[2]);
                var i3num = p[2] < t[2] ? t[0] : p[0];

                if (a != b)
                {
                    p = new int[] { p[0], a, b };
                    if (b != c)
                    {
                        var i2 = new int[] { p[0] + t[0], b, c };
                        heap.Enqueue(i2, i2[1]);
                    }

                }
                else
                {
                    p = new int[] { p[0] + t[0], b, c };
                }

                if (c != d)
                {
                    var i3 = new int[] { i3num, c, d };
                    heap.Enqueue(i3, i3[1]);
                }
            }
            else
            {
                p = t;
            }
        }
        return p[0] <= capacity;
    }
    #endregion

    // 1926. Nearest Exit from Entrance in Maze
    // You are given an m x n matrix maze (0-indexed) with empty cells (represented as '.') and walls (represented as '+').
    // You are also given the entrance of the maze, where entrance = [entrancerow, entrancecol]
    // denotes the row and column of the cell you are initially standing at.
    // In one step, you can move one cell up, down, left, or right. You cannot step into a cell with a wall, and you cannot step outside the maze.
    // Your goal is to find the nearest exit from the entrance. An exit is defined as an empty cell that is at the border of the maze.
    // The entrance does not count as an exit.
    // Return the number of steps in the shortest path from the entrance to the nearest exit, or -1 if no such path exists.
    // BFS, O(m*n)
    #region 1926. Nearest Exit from Entrance in Maze
    public int NearestExit(char[][] maze, int[] entrance)
    {
        var m = maze.Length;
        var n = maze[0].Length;
        var dist = new int?[m, n];
        dist[entrance[0], entrance[1]] = 0;
        var dI = new int[] { 1, -1, 0, 0 };
        var dJ = new int[] { 0, 0, 1, -1 };
        var queue = new Queue<(int, int)>();
        queue.Enqueue((entrance[0], entrance[1]));
        while (queue.Count > 0)
        {
            var (i, j) = queue.Dequeue();
            for (int d = 0; d < 4; d++)
            {
                var ii = i + dI[d];
                var jj = j + dJ[d];
                if (ii < 0 || ii >= m || jj < 0 || jj >= n || maze[ii][jj] == '+') continue; // вышли за границы, либо стена
                if (dist[ii, jj].HasValue) continue;
                dist[ii, jj] = dist[i, j] + 1;
                if (ii == 0 || ii == m - 1 || jj == 0 || jj == n - 1)
                {
                    // если на границе, то это выход, возвращаем расстояние, т.к. расстояние от одного узла до другого ввсегда 1,
                    // то BFS гарантирует, что это минимальное расстояние
                    return dist[ii, jj].Value;
                }

                queue.Enqueue((ii, jj));
            }
        }

        return -1;
    }
    #endregion

    // 718. Maximum Length of Repeated Subarray
    // Given two integer arrays nums1 and nums2, return the maximum length of a subarray that appears in both arrays.
    // 
    // Longest Common Substring, DP, O(m*n)
    #region 718. Maximum Length of Repeated Subarray
    public int FindLength(int[] nums1, int[] nums2)
    {
        var m = nums1.Length;
        var n = nums2.Length;
        var dp = new int[m + 1, n + 1];
        var result = 0;
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                if (nums1[i] == nums2[j])
                {
                    dp[i + 1, j + 1] = dp[i, j] + 1;
                    result = Math.Max(result, dp[i + 1, j + 1]);
                }
            }
        }

        return result;
    }
    #endregion

    // 881. Boats to Save People
    // You are given an array people where people[i] is the weight of the ith person,
    // and an infinite number of boats where each boat can carry a maximum weight of limit.
    // Each boat carries at most two people at the same time, provided the sum of the weight of those people is at most limit.
    // Return the minimum number of boats to carry every given person.
    // Greedy, two pointers, O(nlogn)
    #region 881. Boats to Save People
    // Идея: самого тяжелого отправляем всегда, самого легкого садим всесте с ним, только если он помещается
    public int NumRescueBoats(int[] people, int limit)
    {
        var n = people.Length;
        Array.Sort(people, (a, b) => b.CompareTo(a)); // сортируем в обратном порядке, тяжелые первые.
        var result = 0;
        var r = n - 1; // указатель на самого легкого человека
        for (int l = 0; l <= r; l++)
        {
            if (people[l] + people[r] <= limit)
            {
                r--; // если помещается, то садим самого легкого вместе с тяжелым
            }
            result++;
        }

        return result;
    }

    public int NumRescueBoats_optimalButLessElegant(int[] people, int limit)
    {
        var n = people.Length;
        Array.Sort(people);
        var result = 0;
        var l = 0;
        var r = n - 1;
        while (l <= r)
        {
            if (people[l] + people[r] > limit)
            {
                r--;
            }
            else
            {
                l++;
                r--;
            }
            result++;
        }

        return result;
    }

    public int NumRescueBoats_notOptimal(int[] people, int limit)
    {
        var n = people.Length;
        var saved = new bool[n];
        Array.Sort(people);
        var result = 0;
        for (int i = 0; i < n; i++)
        {
            if (saved[i]) continue;

            for (int j = n - 1; j > i; j--) // TODO: этот перебор можно оптимизировать, идея: два указателя
            {
                if (saved[j]) continue;
                if (people[i] + people[j] <= limit)
                {
                    saved[i] = true;
                    saved[j] = true;
                    result++;
                    break;
                }
            }

            if (!saved[i])
            {
                saved[i] = true;
                result++;
            }
        }

        return result;
    }
    #endregion

    // 986. Interval List Intersections
    // You are given two lists of closed intervals, firstList and secondList, where firstList[i] = [starti, endi] and secondList[j] = [startj, endj].
    // Each list of intervals is pairwise disjoint and in sorted order.
    // Return the intersection of these two interval lists.
    // A closed interval [a, b] (with a <= b) denotes the set of real numbers x with a <= x <= b.
    // The intersection of two closed intervals is a set of real numbers that are either empty or represented as a closed interval.
    // For example, the intersection of [1, 3] and [2, 4] is [2, 3].
    #region 986. Interval List Intersections
    public int[][] IntervalIntersection(int[][] firstList, int[][] secondList)
    {
        var m = firstList.Length;
        var n = secondList.Length;
        if (m == 0 || n == 0) return Array.Empty<int[]>();

        var i = 0;
        var j = 0;
        var result = new List<int[]>();
        while (i < m && j < n)
        {
            var a = firstList[i];
            var b = secondList[j];
            if (a[1] < b[0])
            {
                i++;
                continue;
            }
            if (a[0] > b[1])
            {
                j++;
                continue;
            }
            var res = new int[2];
            res[0] = Math.Max(a[0], b[0]);
            res[1] = Math.Min(a[1], b[1]);
            result.Add(res);
            if (a[1] < b[1])
            {
                i++;
                // b[0] = res[1]; // optional
                // b[1] = Math.Max(a[1], b[1]); // useless т.к. a[1] < b[1]
            }
            else
            {
                j++;
                // a[0] = res[1]; // optional
                // a[1] = Math.Max(a[1], b[1]); // useless т.к. a[1] >= b[1]
            }
        }

        return result.ToArray();
    }
    #endregion

    // 1011. Capacity To Ship Packages Within D Days
    // A conveyor belt has packages that must be shipped from one port to another within days days.
    // The ith package on the conveyor belt has a weight of weights[i].
    // Each day, we load the ship with packages on the conveyor belt (in the order given by weights).
    // We may not load more weight than the maximum weight capacity of the ship.
    // Return the least weight capacity of the ship that will result in all the packages on the conveyor belt being shipped within days days.
    // Binary search
    #region 1011. Capacity To Ship Packages Within D Days
    public int ShipWithinDays(int[] weights, int days)
    {
        var n = weights.Length;
        var l = 0;
        var r = 0;
        for (int i = 0; i < n; i++)
        {
            r += weights[i];
        }
        while (l < r)
        {
            var m = ((r - l) / 2) + l;
            var d = 1;
            var ship = 0;
            for (int i = 0; i < n; i++)
            {
                if (weights[i] > m)
                {
                    d = int.MaxValue;
                    break;
                }
                ship += weights[i];
                if (ship > m)
                {
                    d++;
                    ship = weights[i];
                }

                if (d > days) break;
            }

            if (d > days)
            {
                l = m + 1;
            }
            else
            {
                r = m;
            }
        }
        return l;
    }
    #endregion

    // 863. All Nodes Distance K in Binary Tree
    #region 863. All Nodes Distance K in Binary Tree
    // Given the root of a binary tree, the value of a target node target, and an integer k,
    // return an array of the values of all nodes that have a distance k from the target node.
    // You can return the answer in any order.
    // DFS + parent dictionary
    public IList<int> DistanceK(TreeNode root, TreeNode target, int k)
    {
        var result = new List<int>();
        var parent = new Dictionary<TreeNode, TreeNode>();
        dfs1(root, null);
        dfs2(target, 0, null);

        return result;

        void dfs2(TreeNode node, int dst, TreeNode prev)
        {
            if (node is null || dst > k) return;
            if (dst == k)
            {
                result.Add(node.val);
                return;
            }

            if (node.left != prev) dfs2(node.left, dst + 1, node);
            if (node.right != prev) dfs2(node.right, dst + 1, node);
            if (parent[node] != prev) dfs2(parent[node], dst + 1, node);
        }

        void dfs1(TreeNode node, TreeNode prev)
        {
            if (node is null) return;

            parent[node] = prev;
            dfs1(node.left, node);
            dfs1(node.right, node);
        }
    }
    #endregion

    // 1642. Furthest Building You Can Reach
    // You are given an integer array heights representing the heights of buildings, some bricks, and some ladders.
    // You start your journey from building 0 and move to the next building by possibly using bricks or ladders.
    // While moving from building i to building i+1 (0-indexed),
    // - If the current building's height is greater than or equal to the next building's height, you do not need a ladder or bricks.
    // - If the current building's height is less than the next building's height, you can either use one ladder or (h[i+1] - h[i]) bricks.
    // Return the furthest building index (0-indexed) you can reach if you use the given ladders and bricks optimally.
    // Greedy, priority queue
    #region 1642. Furthest Building You Can Reach
    public int FurthestBuilding(int[] heights, int bricks, int ladders)
    {
        var n = heights.Length;
        var heap = new PriorityQueue<int, int>();
        for (int i = 0; i < n - 1; i++)
        {
            var h = heights[i + 1] - heights[i];
            if (h <= 0) continue;
            heap.Enqueue(h, -h);

            bricks -= h;
            while (bricks < 0 && heap.Count > 0 && ladders > 0)
            {
                bricks += heap.Dequeue();
                ladders--;
            }
            if (bricks < 0) return i;
        }

        return n - 1;
    }
    #endregion

    // 901. Online Stock Span
    // Design an algorithm that collects daily price quotes for some stock and returns the span of that stock's price for the current day.
    // The span of the stock's price in one day is the maximum number of consecutive days (starting from that day and going backward)
    // for which the stock price was less than or equal to the price of that day.
    // - For example, if the prices of the stock in the last four days are [7,2,1,2] and the price of the stock today is 2,
    //   then the span of today is 4 because starting from today, the price of the stock was less than or equal to 2 for 4 consecutive days.
    // - Also, if the prices of the stock in the last four days is [7,34,1,2] and the price of the stock today is 8,
    //   then the span of today is 3 because starting from today, the price of the stock was less than or equal 8 for 3 consecutive days.
    //
    // Implement the StockSpanner class:
    // - StockSpanner() Initializes the object of the class.
    // - int next(int price) Returns the span of the stock's price given that today's price is price.
    #region 901. Online Stock Span
    public class StockSpanner
    {
        private Stack<(int p, int i)> _stack;
        private int _count = 0;

        public StockSpanner()
        {
            _stack = new Stack<(int, int)>();
        }

        public int Next(int price)
        {
            while (_stack.Count > 0 && _stack.Peek().p <= price)
            {
                _stack.Pop();
            }
            _count++;
            var result = _stack.Count > 0
                ? _count - _stack.Peek().i
                : _count;
            _stack.Push((price, _count));
            return result;
        }
    }
    #endregion

    // 93. Restore IP Addresses
    // A valid IP address consists of exactly four integers separated by single dots. Each integer is between 0 and 255 (inclusive) and cannot have leading zeros.
    // - For example, "0.1.2.201" and "192.168.1.1" are valid IP addresses, but "0.011.255.245", "192.168.1.312" and "192.168@1.1" are invalid IP addresses.
    // Given a string s containing only digits, return all possible valid IP addresses that can be formed by inserting dots into s.
    // You are not allowed to reorder or remove any digits in s. You may return the valid IP addresses in any order.
    #region 93. Restore IP Addresses
    public IList<string> RestoreIpAddresses(string s)
    {
        var n = s.Length;
        var result = new HashSet<string>();

        dp(s.ToCharArray(), 4, "");

        return result.ToArray();

        void dp(char[] str, int dots, string ip)
        {
            if (dots <= 0)
            {
                if (str.Length == 0)
                {
                    result.Add(ip);
                }
                return;
            }

            var next1 = str.Take(1).ToArray();
            if (isValid(next1))
            {
                var candidate = ip.Length > 0
                    ? $"{ip}.{new string(next1)}"
                    : new string(next1);
                dp(str.Skip(1).ToArray(), dots - 1, candidate);
            }
            var next2 = str.Take(2).ToArray();
            if (isValid(next2))
            {
                var candidate = ip.Length > 0
                    ? $"{ip}.{new string(next2)}"
                    : new string(next2);
                dp(str.Skip(2).ToArray(), dots - 1, candidate);
            }
            var next3 = str.Take(3).ToArray();
            if (isValid(next3))
            {
                var candidate = ip.Length > 0
                    ? $"{ip}.{new string(next3)}"
                    : new string(next3);
                dp(str.Skip(3).ToArray(), dots - 1, candidate);
            }
        }

        bool isValid(char[] str)
        {
            if (str.Length == 1) return true;
            if (str.Length == 2 && str[0] > '0') return true;
            if (str.Length == 3)
            {
                if (str[0] == '1') return true;
                if (str[0] == '2')
                {
                    if (str[1] < '5') return true;
                    if (str[1] == '5' && str[2] <= '5') return true;
                }
            }

            return false;
        }
    }
    #endregion

    // 1319. Number of Operations to Make Network Connected
    // There are n computers numbered from 0 to n - 1 connected by ethernet cables connections forming a network
    // where connections[i] = [ai, bi] represents a connection between computers ai and bi.
    // Any computer can reach any other computer directly or indirectly through the network.
    // You are given an initial computer network connections.
    // You can extract certain cables between two directly connected computers,
    // and place them between any pair of disconnected computers to make them directly connected.
    // Return the minimum number of times you need to do this in order to make all the computers connected. If it is not possible, return -1.
    // DFS, component counting, компоненты связности
    #region 1319. Number of Operations to Make Network Connected
    // TODO: можно упростить, нам заранее известно количество соединений, если их меньше чем n-1, то соединить сеть невозможно
    // А если их больше, то просто считаем количество компонент связности и возвращаем их количество минус один
    public int MakeConnected(int n, int[][] connections)
    {
        var adj = new IList<int>[n];
        foreach (var c in connections)
        {
            var a = c[0];
            var b = c[1];
            if (adj[a] is null) adj[a] = new List<int>();
            if (adj[b] is null) adj[b] = new List<int>();
            adj[a].Add(b);
            adj[b].Add(a);
        }

        var compCount = 0;
        var accessCables = 0;
        var visited = new bool[n];
        for (int i = 0; i < n; i++)
        {
            if (visited[i]) continue;

            compCount++;
            var connects = new HashSet<(int, int)>();
            var nodes = new HashSet<int>();

            var stack = new Stack<int>();
            stack.Push(i);
            while (stack.Count > 0)
            {
                var a = stack.Pop();
                if (visited[a]) continue;
                visited[a] = true;
                nodes.Add(a);
                if (adj[a] is null || adj[a].Count <= 0) continue;
                foreach (var b in adj[a])
                {
                    if (!visited[b])
                    {
                        var aa = Math.Min(a, b);
                        var bb = Math.Max(a, b);
                        connects.Add((aa, bb));
                        stack.Push(b);
                    }
                }
            }

            var aCables = connects.Count - nodes.Count + 1;
            if (aCables > 0) accessCables += aCables;
        }

        if (accessCables >= compCount - 1)
        {
            return compCount - 1;
        }

        return -1;
    }
    #endregion

    // 2342. Max Sum of a Pair With Equal Sum of Digits
    // You are given a 0-indexed array nums consisting of positive integers.
    // You can choose two indices i and j, such that i != j, and the sum of digits of the number nums[i] is equal to that of nums[j].
    // Return the maximum value of nums[i] + nums[j] that you can obtain over all possible indices i and j that satisfy the conditions.
    // If no such pair of indices exists, return -1.
    //
    // Бля, хуй знает, без темы. Сложность O(n).
    #region 2342. Max Sum of a Pair With Equal Sum of Digits
    public int MaximumSum(int[] nums)
    {
        var n = nums.Length;
        var cache = new Dictionary<int, int>();
        var result = -1;
        for (int i = 0; i < n; i++)
        {
            var sum = dSum(nums[i]);
            if (!cache.ContainsKey(sum))
            {
                cache[sum] = nums[i];
            }
            else
            {
                var a = cache[sum];
                var b = nums[i];
                result = Math.Max(result, a + b);
                cache[sum] = Math.Max(a, b);
            }
        }

        return result;

        int dSum(int a)
        {
            var num = a;
            var sum = 0;
            while (num > 0)
            {
                sum += num % 10;
                num /= 10;
            }
            return sum;
        }
    }
    #endregion

    // 1004. Max Consecutive Ones III
    // Given a binary array nums and an integer k, return the maximum number of consecutive 1's in the array if you can flip at most k 0's.
    // 
    // Two pointers, sliding window, O(n)
    #region 1004. Max Consecutive Ones III
    public int LongestOnes(int[] nums, int k)
    {
        var n = nums.Length;
        var l = 0;
        var flip = 0;
        var result = 0;

        for (int r = 0; r < n; r++)
        {
            if (nums[r] == 0) flip++;

            while (l < r && flip > k)
            {
                if (nums[l] == 0) flip--;
                l++;
            }

            if (flip <= k)
            {
                result = Math.Max(result, r - l + 1);
            }
        }

        return result;
    }
    #endregion

    // 1109. Corporate Flight Bookings
    // There are n flights that are labeled from 1 to n.
    // You are given an array of flight bookings bookings, where bookings[i] = [firsti, lasti, seatsi] represents a booking for flights
    // firsti through lasti (inclusive) with seatsi seats reserved for each flight in the range.
    // Return an array answer of length n, where answer[i] is the total number of seats reserved for flight i.
    //
    // Разностная сумма, Difference Array, O(n + m)
    #region 1109. Corporate Flight Bookings
    // Naive solution, Not optimal
    public int[] CorpFlightBookings_Naive(int[][] bookings, int n)
    {
        var result = new int[n];
        foreach (var b in bookings)
        {
            for (int j = b[0] - 1; j < b[1]; j++)
            {
                result[j] += b[2];
            }
        }
        return result;
    }

    // Optimal solution, O(n + m)
    public int[] CorpFlightBookings(int[][] bookings, int n)
    {
        var add = new int[n];
        foreach (var b in bookings)
        {
            add[b[0] - 1] += b[2];
            if (b[1] < n)
                add[b[1]] -= b[2];
        }
        var sum = 0;
        var result = new int[n];
        for (int i = 0; i < n; i++)
        {
            sum += add[i];
            result[i] = sum;
        }
        return result;
    }
    #endregion

    // 1314. Matrix Block Sum
    // Given a m x n matrix mat and an integer k, return a matrix answer where each answer[i][j] is the sum of all elements mat[r][c] for:
    // 1) i - k <= r <= i + k,
    // 2) j - k <= c <= j + k, and
    // 3) (r, c) is a valid position in the matrix.
    // Prefix Sum in matrix, O(m*n)
    #region 1314. Matrix Block Sum
    // Идея: считаем префиксную сумму, потом для каждой ячейки считаем сумму блока через префиксную сумму
    public int[][] MatrixBlockSum(int[][] mat, int k)
    {
        var m = mat.Length;
        var n = mat[0].Length;
        var pref = new int[m + 1][];
        for (int i = 0; i <= m; i++)
        {
            pref[i] = new int[n + 1];
        }

        for (int i = 1; i <= m; i++)
        {
            for (int j = 1; j <= n; j++)
            {
                var topLeft = pref[i - 1][j - 1];
                var left = pref[i][j - 1];
                var top = pref[i - 1][j];
                pref[i][j] = mat[i - 1][j - 1] + left + top - topLeft;
            }
        }

        var result = new int[m][];
        for (int i = 0; i < m; i++)
        {
            result[i] = new int[n];
            for (int j = 0; j < n; j++)
            {
                var iT = Math.Max(i - k, 0);
                var jL = Math.Max(j - k, 0);
                var iB = Math.Min(i + k + 1, m);
                var jR = Math.Min(j + k + 1, n);
                var topLeft = pref[iT][jL];
                var left = pref[iB][jL];
                var top = pref[iT][jR];
                var rightBottom = pref[iB][jR];

                result[i][j] = rightBottom - left - top + topLeft;
            }
        }
        return result;
    }
    #endregion

    // 
    #region
    #endregion

    // 
    #region
    #endregion

    // 1335. Minimum Difficulty of a Job Schedule
    // HARD
    #region 1335. Minimum Difficulty of a Job Schedule
    // TODO
    #endregion

    // 
    #region
    #endregion

    // 
    #region
    #endregion
}
