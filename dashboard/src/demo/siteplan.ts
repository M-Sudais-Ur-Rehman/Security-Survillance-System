// Drawn site plan used as the map background in the demo (remote map tiles can't load there).
const C: [number, number] = [33.6844, 73.0479];
const LAT0 = -0.004, LAT1 = 0.0042, LON0 = -0.0048, LON1 = 0.0048, W = 1000, H = 1030;
const X = (dLon: number) => ((dLon - LON0) / (LON1 - LON0)) * W;
const Y = (dLat: number) => ((LAT1 - dLat) / (LAT1 - LAT0)) * H;
const rect = (la1: number, lo1: number, la2: number, lo2: number, fill: string, extra = "") =>
  `<rect x="${X(lo1)}" y="${Y(la1)}" width="${X(lo2) - X(lo1)}" height="${Y(la2) - Y(la1)}" fill="${fill}" ${extra}/>`;
const text = (la: number, lo: number, s: string, size = 15, fill = "#64748b") => `<text x="${X(lo)}" y="${Y(la)}" font-size="${size}" fill="${fill}" font-family="Inter,system-ui,sans-serif" text-anchor="middle">${s}</text>`;
const road = (pts: [number, number][], w = 26) => `<polyline points="${pts.map(([a, b]) => `${X(b)},${Y(a)}`).join(" ")}" fill="none" stroke="#273449" stroke-width="${w}" stroke-linejoin="round"/><polyline points="${pts.map(([a, b]) => `${X(b)},${Y(a)}`).join(" ")}" fill="none" stroke="#3b4a60" stroke-width="1.5" stroke-dasharray="14 12"/>`;

const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
<rect width="${W}" height="${H}" fill="#0b1220"/>
${rect(0.0032, -0.0036, -0.0026, 0.0036, "#0e1729", 'stroke="#1e293b" stroke-width="3"')}
${rect(0.0031, -0.0035, 0.0016, -0.0018, "#0f2a1f")}${rect(-0.0012, 0.0018, -0.0025, 0.0035, "#0f2a1f")}${rect(-0.0014, -0.0035, -0.0025, -0.0016, "#0f2a1f")}
${road([[0.0042, -0.0021], [0.0025, -0.0021], [0.0025, 0.0028], [-0.0018, 0.0028], [-0.0018, -0.0028], [0.0025, -0.0028], [0.0025, -0.0021]])}
${road([[0.0008, -0.0012], [0.0008, 0.0014], [-0.0009, 0.0014], [-0.0009, -0.0012], [0.0008, -0.0012]], 16)}
${road([[0.0025, 0.0002], [0.0008, 0.0002]], 16)}${road([[-0.0018, 0.0002], [-0.0009, 0.0002]], 16)}
${road([[0.004, -0.0048], [0.004, 0.0048]], 34)}
${rect(0.0024, 0.0003, 0.0016, 0.0024, "#172033", 'stroke="#334155"')}
${Array.from({ length: 12 }, (_, i) => `<line x1="${X(0.00045 + i * 0.00017)}" y1="${Y(0.0024)}" x2="${X(0.00045 + i * 0.00017)}" y2="${Y(0.0021)}" stroke="#475569"/><line x1="${X(0.00045 + i * 0.00017)}" y1="${Y(0.0019)}" x2="${X(0.00045 + i * 0.00017)}" y2="${Y(0.0016)}" stroke="#475569"/>`).join("")}
${rect(0.0006, -0.001, -0.0007, 0.0012, "#1c2638", 'stroke="#3b4a60" stroke-width="2" rx="4"')}
${rect(0.0002, -0.0009, -0.0002, 0.0011, "#141c2b")}
${rect(-0.0003, -0.0004, -0.0008, 0.0002, "#2a1a1f")}
${rect(0.0019, -0.0034, 0.0011, -0.0024, "#1c2638", 'stroke="#3b4a60"')}${rect(-0.0011, 0.0016, -0.0016, 0.0026, "#1c2638", 'stroke="#3b4a60"')}${rect(-0.0011, -0.0026, -0.0016, -0.0016, "#1c2638", 'stroke="#3b4a60"')}
${rect(0.0027, -0.0024, 0.0023, -0.0018, "#3f3a22", 'stroke="#fbbf24" stroke-width="2"')}
${text(0.00083, 0.0001, "Main block", 17, "#94a3b8")}${text(-0.00058, -0.0001, "Server room", 12, "#f87171")}
${text(0.0025, 0.00135, "Parking north", 14)}${text(0.0029, -0.0021, "Main gate", 13, "#fbbf24")}${text(0.0015, -0.0029, "Workshop", 13)}
${text(-0.0017, 0.0021, "Hostel A", 13)}${text(-0.0017, -0.0021, "Cafeteria", 13)}${text(0.0024, -0.0031, "Lawn", 13, "#22543d")}${text(0.0041, 0, "Service road", 13)}
</svg>`;
(window as unknown as Record<string, unknown>).__demoBase = {
  url: "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg),
  bounds: [[C[0] + LAT0, C[1] + LON0], [C[0] + LAT1, C[1] + LON1]],
};
