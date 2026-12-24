#ifndef GMX_EWALD_CPM_PBC_H
#define GMX_EWALD_CPM_PBC_H

#include <cmath>

// GROMACS stores box vectors as rows of a lower triangular matrix.
// Return a shortest displacement within radius, or a displacement outside
// radius if no image qualifies. In XY mode z is never wrapped.
template<typename T, typename Box>
inline void cpmImage(const Box& box, bool xyz, T radius, T& dx, T& dy, T& dz)
{
    const T ax = box[0][0], by = box[1][1], cz = box[2][2];
    const T bx = box[1][0], cx = box[2][0], cy = box[2][1];
    if (bx == 0 && (!xyz || (cx == 0 && cy == 0)))
    {
        dx -= ax * std::round(dx / ax);
        dy -= by * std::round(dy / by);
        if (xyz)
        {
            dz -= cz * std::round(dz / cz);
        }
        return;
    }

    // Enumerate only lattice planes intersecting the search sphere.
    // For a fixed (c,b) shift the nearest a shift is uniquely determined
    // up to ties. Rounding fractional coordinates alone can miss an image.
    const T x = dx, y = dy, z = dz;
    T best = radius * radius;
    const int firstC = xyz ? int(std::ceil((z - radius) / cz)) : 0;
    const int lastC  = xyz ? int(std::floor((z + radius) / cz)) : 0;
    for (int c = firstC; c <= lastC; ++c)
    {
        const T tz = z - c * cz;
        const T ty = y - c * cy;
        const int firstB = int(std::ceil((ty - radius) / by));
        const int lastB  = int(std::floor((ty + radius) / by));
        for (int b = firstB; b <= lastB; ++b)
        {
            const T ry = ty - b * by;
            const T tx = x - c * cx - b * bx;
            const T rx = tx - ax * std::round(tx / ax);
            const T r2 = rx * rx + ry * ry + tz * tz;
            if (r2 < best)
            {
                best = r2;
                dx = rx;
                dy = ry;
                dz = tz;
            }
        }
    }
}
#endif
