// Command webserver runs the GPU cache allocator visualization.
package main

import (
	"flag"
	"fmt"
	"log"
	"net/http"

	"gpucache/web"
)

func main() {
	addr := flag.String("addr", ":8080", "listen address")
	flag.Parse()

	srv := web.New()
	fmt.Printf("GPU 显存缓存分配器可视化已启动: http://localhost%s\n", *addr)
	fmt.Println("按 Ctrl+C 退出")
	log.Fatal(http.ListenAndServe(*addr, srv.Handler()))
}
