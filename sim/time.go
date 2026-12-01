package sim

import "time"

type duration = time.Duration

func durationFromNS(ns int64) time.Duration { return time.Duration(ns) }
