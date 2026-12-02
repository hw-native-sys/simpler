; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmul.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__prepare_virtual_0(ptr addrspace(6) %0, i32 %1) #0 {
  %3 = getelementptr i32, ptr addrspace(6) %0, i64 128
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %20, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %21

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 6)
  %9 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 16)
  %12 = extractvalue { <256 x i1>, i32 } %11, 0
  %13 = extractvalue { <256 x i1>, i32 } %11, 1
  %14 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %9, i32 -1, <256 x i1> %8)
  %15 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 127, <256 x i1> %10, i32 1)
  %16 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %1, <256 x i1> %10, i32 1)
  %17 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %14, <64 x i32> %15, <256 x i1> %8)
  %18 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %17, i32 16385, <256 x i1> %8)
  %19 = call <64 x i32> @llvm.hivm.vmul.s.x.v64i32(<64 x i32> %18, <64 x i32> %16, <256 x i1> %8)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %19, ptr addrspace(6) %3, i32 0, i32 2, i32 0, <256 x i1> %12)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %7
  %20 = add i64 %5, 1
  br label %4, !llvm.loop !1

21:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
