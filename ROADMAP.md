# Roadmap

Open work, with what is known so far, so that it can be continued at any time. Nothing here
exists yet. What the current version cannot do is listed in the
[known limitations](ARCHITECTURE.md#known-limitations).

| Topic | Effort | Waits for |
|---|---|---|
| [1. A better built-in heuristic](#1-a-better-built-in-heuristic) | Large, four pull requests | One decision |
| [2. One place, many instances](#2-one-place-many-instances) | Small | |
| [3. Maps of real places by name](#3-maps-of-real-places-by-name) | Medium | |
| [4. City sizes from population data](#4-city-sizes-from-population-data) | Medium | The data |
| [5. Hybrid vehicles](#5-hybrid-vehicles) | Medium | |
| [6. More realistic streets and energy](#6-more-realistic-streets-and-energy) | Several small ones | Advice from an expert for divided roads |
| [7. Faster suites with streets](#7-faster-suites-with-streets) | Medium | A need for it |

## 1. A better built-in heuristic

**Goal.** Shorter routes and shared rides, in seconds: at most 20% longer than those of PyVRP
on the same freight instances, and less than 1 min for the largest instances.

**What is known**
- The current heuristic only adds requests at the end of a route. Its routes are 85-193%
  longer than those of PyVRP ([benchmarks](GUIDE.md#benchmarks)).
- *Freight, any position.* A trial served the stops in the order in which their windows
  close, each at the position with the smallest detour. On 12 VRPB instances (4 each of S,
  M, and L with random stops, hard time windows, and no energy), routes were 22-44% shorter,
  with the same number of vehicles or one fewer.
- *Shared rides.* A trial put every ride at the cheapest pair of positions among the last
  seven of each route, and compared this with rides that are not shared. It solved 10 of 12
  clustered DARP instances with 200 rides, with 12-24% fewer km.
- Both trials were too slow, as `insert_request()` computes the whole route again for every
  position.

**Steps**, one pull request each:
1. Check an insertion without computing the whole route: store per stop how much later the
   agent may arrive, and the highest load until the end of the route. The results must stay
   exactly the same.
2. Insert freight stops and rides at any position, with shared rides and charging stops.
3. Improve the solution: remove some requests and insert them again, for a fixed number of
   rounds. A time limit is not possible, since a recipe has to give the same instance on
   every computer.
4. Run the benchmarks again, and update tables and pictures.

Each step that changes the fleet needs a new version of the scenario generator, as the
heuristic decides on the number of agents.

**Decision needed.** Should the fleet of a DARP instance rely on shared rides? Then fleets
are smaller and closer to practice, but algorithms without shared rides may find no
solution. Suggestion: yes, with a setting to turn it off.

## 2. One place, many instances

Keep the map, depots, and stations, and generate only the requests anew, for example for
every day of a year. All instances of a suite share a map already, but each one has its own
depots and stations. The place needs its own seed, separate from that of the requests, and
the recipe has to contain both.

## 3. Maps of real places by name

`StreetMap.from_osm("Paderborn, Germany")`, with `osmnx` as an optional dependency.
- OpenStreetMap changes every day, so the map has to be saved with the instance. A recipe
  with only the name would not give the same result later.
- The files need the attribution "© OpenStreetMap contributors" and the ODbL license.
- `scripts/collect_reference_data.py` already downloads, cleans, and simplifies real places.

## 4. City sizes from population data

Choose the size of a generated town by its number of inhabitants, with areas and densities
of European cities. This needs a dataset with a license that allows it.

## 5. Hybrid vehicles

A vehicle with a battery and a tank. Today, an agent has one energy store: electric, fueled,
or a type of your own. Needed are a second store in the agents and nodes, a rule for which one
is used first, and stations that fill either of them.

## 6. More realistic streets and energy

- **Accelerating and braking.** Energy use follows from the speeds of the driving cycle only.
  Adding the changes of speed needs a value for how much energy braking recovers.
- **Divided roads.** Left turns and stops on the other side need a detour in reality. The
  rules for where medians are open should be checked by a traffic engineer first.
- **Grid city.** Streets are too short and too straight. 17 settings were tried. The length
  changes in steps, since a whole number of streets has to fit between two main roads, so
  a distance between main roads that varies within a map is the next idea.
- **Old town and small town.** Blocks are too compact, and the length of streets and the share
  of main roads differ a little from the real places.
- **Driveways.** Streets with many driveways could be slower than their speed limit.

`scripts/measure_streets.py` shows how close the generated towns are. Compare on seeds that
were not used to choose the settings.

## 7. Faster suites with streets

All instances of a suite have the same map, so the fastest routes from each crossing could be
kept. This saves at most about a third of the time for size L, as the search is about half of
it, and costs hundreds of MB. Without a need for much larger suites, it is not worth it.

## Open question: a maximum delay for freight

Freight may be any time late by default, at a cost of 0.625 € per minute. As the fleet grows
while this lowers the total cost, 2-7% of the stops with both deliveries and pickups were late
in S, M, and L (36 instances per context), by at most 63 min. A default limit of, say, 30 min
would exclude the longest delays. It would also change these instances, and algorithms would
have to respect it. Until this is decided, pass `ScenarioLimits(max_delay_min=30.0)`.
