// kRPC service bridging the Trajectories mod's aerodynamic impact
// prediction to Python. Built 2026-08-25 (user order: 纳入 trajectory
// 气动预测). C# 5 syntax only -- compiled with the .NET Framework csc.
//
// Install: GameData\kRPC.Trajectories\KRPC.Trajectories.dll, restart KSP.
// Python:  conn.trajectories.impact_lat_lon() -> [lat, lon] or [].

using System;
using System.Collections.Generic;
using KRPC.Service;
using KRPC.Service.Attributes;

namespace KRPCTrajectories
{
    [KRPCService(Name = "Trajectories", GameScene = GameScene.Flight)]
    public static class TrajectoriesService
    {
        /// <summary>True when Trajectories has a computed impact.</summary>
        [KRPCProcedure]
        public static bool Ready()
        {
            double? t = Trajectories.API.GetTimeTillImpact();
            return t.HasValue;
        }

        /// <summary>Seconds till impact, -1 when unavailable.</summary>
        [KRPCProcedure]
        public static double TimeTillImpact()
        {
            double? t = Trajectories.API.GetTimeTillImpact();
            return t.HasValue ? t.Value : -1.0;
        }

        /// <summary>[lat, lon] of the aerodynamic impact point, or an
        /// empty list when no prediction exists.</summary>
        [KRPCProcedure]
        public static IList<double> ImpactLatLon()
        {
            List<double> outp = new List<double>();
            UnityEngine.Vector3? p = Trajectories.API.GetImpactPosition();
            Vessel v = FlightGlobals.ActiveVessel;
            if (p.HasValue && v != null && v.mainBody != null)
            {
                CelestialBody b = v.mainBody;
                Vector3d world = b.position + (Vector3d)p.Value;
                outp.Add(b.GetLatitude(world));
                outp.Add(b.GetLongitude(world));
            }
            return outp;
        }

        /// <summary>Force the retrograde descent profile (matches the
        /// controller's zero-lean doctrine) and keep it computing in
        /// the background.</summary>
        [KRPCProcedure]
        public static void SetRetrograde()
        {
            Trajectories.API.AlwaysUpdate = true;
            Trajectories.API.RetrogradeEntry = true;
            Trajectories.API.ResetDescentProfile(Math.PI);
        }

        /// <summary>Point the Trajectories target marker (map view).</summary>
        [KRPCProcedure]
        public static void SetTarget(double lat, double lon)
        {
            Trajectories.API.SetTarget(lat, lon, null);
        }
    }
}
