package workload

import "fmt"

func fmtIndex(base string, idx int) string {
	return fmt.Sprintf("%s:L%d", base, idx)
}
