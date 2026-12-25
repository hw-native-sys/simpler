; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vcadd.s.x.v64i32.v64i32(<64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_routed_swiglu_quant_0_0(ptr addrspace(6) %0) #0 {
  %2 = getelementptr i32, ptr addrspace(6) %0, i64 9216
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %13, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %14

6:                                                ; preds = %3
  %7 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 12)
  %8 = extractvalue { <256 x i1>, i32 } %7, 0
  %9 = extractvalue { <256 x i1>, i32 } %7, 1
  %10 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %11 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %0, <64 x i32> %10, <256 x i1> %8)
  %12 = call <64 x i32> @llvm.hivm.vcadd.s.x.v64i32.v64i32(<64 x i32> %11, <256 x i1> %8)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %12, ptr addrspace(6) %2, i32 0, i32 5, i32 0, <256 x i1> undef)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %6
  %13 = add i64 %4, 1
  br label %3, !llvm.loop !1

14:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
