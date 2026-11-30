; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vcadd.s.x.v64i32.v64i32(<64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.por.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

define void @__pypto_vf__sparse_swa_vector_0(ptr addrspace(6) %0, i32 %1) #0 {
  %3 = getelementptr i32, ptr addrspace(6) %0, i64 128
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 17696
  %5 = getelementptr i32, ptr addrspace(6) %0, i64 17760
  br label %6

6:                                                ; preds = %aivscope.latch, %2
  %7 = phi i64 [ %43, %aivscope.latch ], [ 0, %2 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %44

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 1, i32 0)
  %12 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %13 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %0, i32 256, i32 0, i32 0)
  %14 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %4, i32 0, i32 0, i32 0)
  %15 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 63)
  %16 = extractvalue { <256 x i1>, i32 } %15, 0
  %17 = extractvalue { <256 x i1>, i32 } %15, 1
  %18 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %19 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %1, <256 x i1> %10, i32 1)
  %20 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %10, i32 1)
  %21 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 63, <256 x i1> %10, i32 1)
  %22 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %10, i32 1)
  %23 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %11, <64 x i32> %21, <256 x i1> %10)
  %24 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64i32(<64 x i32> %19, <64 x i32> %20, <256 x i1> %10)
  %25 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %12, <64 x i32> %13, <256 x i1> %24)
  %26 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %14, <64 x i32> %23)
  %27 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %14, <64 x i32> %20, <256 x i1> %10)
  %28 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %26, <64 x i32> %25, <256 x i1> %16)
  %29 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %25, <64 x i32> %20, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %25, ptr addrspace(6) %3, i32 0, i32 2, i32 0, <256 x i1> %10)
  %30 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64i32(<64 x i32> %25, <64 x i32> %28, <256 x i1> %10)
  %31 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %29, <256 x i1> %27, <256 x i1> %10)
  %32 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %30, <256 x i1> %29, <256 x i1> %10)
  %33 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %18, <64 x i32> %20, <256 x i1> %31)
  %34 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %22, <64 x i32> %20, <256 x i1> %31)
  %35 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %20, <64 x i32> %22, <256 x i1> %32)
  %36 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64i32(<64 x i32> %25, <64 x i32> %14, <256 x i1> %10)
  %37 = call <64 x i32> @llvm.hivm.vcadd.s.x.v64i32.v64i32(<64 x i32> %34, <256 x i1> %10)
  %38 = call <64 x i32> @llvm.hivm.vcadd.s.x.v64i32.v64i32(<64 x i32> %33, <256 x i1> %10)
  %39 = call <256 x i1> @llvm.hivm.por.z(<256 x i1> %36, <256 x i1> %31, <256 x i1> %10)
  %40 = call <64 x i32> @llvm.hivm.vcadd.s.x.v64i32.v64i32(<64 x i32> %35, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %37, ptr addrspace(6) %5, i32 8, i32 5, i32 0, <256 x i1> undef)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %38, ptr addrspace(6) %5, i32 12, i32 5, i32 0, <256 x i1> undef)
  %41 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %20, <64 x i32> %22, <256 x i1> %39)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %40, ptr addrspace(6) %5, i32 0, i32 5, i32 0, <256 x i1> undef)
  %42 = call <64 x i32> @llvm.hivm.vcadd.s.x.v64i32.v64i32(<64 x i32> %41, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %42, ptr addrspace(6) %5, i32 4, i32 5, i32 0, <256 x i1> undef)
  call void @llvm.hivm.mem.bar.vld.vst()
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %25, ptr addrspace(6) %4, i32 0, i32 2, i32 0, <256 x i1> %10)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %9
  %43 = add i64 %7, 1
  br label %6, !llvm.loop !1

44:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
