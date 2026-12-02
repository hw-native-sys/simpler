; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <256 x i1> @llvm.hivm.por.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vcmax.u.x.v64i32(<64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__detect_reindex_short_rows_0(ptr addrspace(6) %0, i32 %1, i32 %2, i64 %3, i32 %4) #0 {
  %6 = getelementptr i32, ptr addrspace(6) %0, i64 144
  %7 = getelementptr i32, ptr addrspace(6) %0, i64 16
  br label %8

8:                                                ; preds = %aivscope.latch, %5
  %9 = phi i64 [ %75, %aivscope.latch ], [ 0, %5 ]
  %10 = icmp slt i64 %9, 1
  br i1 %10, label %11, label %76

11:                                               ; preds = %8
  %12 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %13 = sext i32 %1 to i64
  %14 = add i64 %13, 63
  %15 = sdiv i64 %14, 64
  %16 = mul i64 %15, 64
  %17 = icmp ne i64 %14, %16
  %18 = icmp slt i64 %14, 0
  %19 = icmp ne i1 %18, false
  %20 = and i1 %17, %19
  %21 = add i64 %15, -1
  %22 = select i1 %20, i64 %21, i64 %15
  %23 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %12, i32 1)
  %24 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %2, <256 x i1> %12, i32 1)
  br label %25

25:                                               ; preds = %29, %11
  %26 = phi i64 [ %39, %29 ], [ 0, %11 ]
  %27 = phi <64 x i32> [ %38, %29 ], [ %23, %11 ]
  %28 = icmp slt i64 %26, %22
  br i1 %28, label %29, label %40

29:                                               ; preds = %25
  %30 = mul i64 %26, 64
  %31 = trunc i64 %30 to i32
  %32 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 %31, i32 0)
  %33 = mul i64 %30, 4
  %34 = getelementptr i8, ptr addrspace(6) %6, i64 %33
  %35 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %34, i32 0, i32 0, i32 0)
  %36 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %32, <64 x i32> %24, <256 x i1> %12)
  %37 = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %35, <64 x i32> %32, <256 x i1> %36)
  %38 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %27, <64 x i32> %37, <256 x i1> %12)
  %39 = add i64 %26, 1
  br label %25

40:                                               ; preds = %25
  %41 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %42 = add i64 %3, 127
  %43 = sdiv i64 %42, 128
  %44 = mul i64 %43, 128
  %45 = icmp ne i64 %42, %44
  %46 = icmp slt i64 %42, 0
  %47 = icmp ne i1 %46, false
  %48 = and i1 %45, %47
  %49 = add i64 %43, -1
  %50 = select i1 %48, i64 %49, i64 %43
  %51 = trunc i64 %50 to i32
  %52 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %7, i32 0, i32 0, i32 0)
  %53 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %7, i32 256, i32 0, i32 0)
  %54 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %51, <256 x i1> %12, i32 1)
  %55 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %12, i32 1)
  %56 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %4, <256 x i1> %12, i32 1)
  %57 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 1, <256 x i1> %12, i32 1)
  %58 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %41, i32 64, <256 x i1> %12)
  %59 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %41, <64 x i32> %54, <256 x i1> %12)
  %60 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %52, <64 x i32> %55, <256 x i1> %12)
  %61 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %52, <64 x i32> %56, <256 x i1> %12)
  %62 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %60, <256 x i1> %59, <256 x i1> %12)
  %63 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %61, <256 x i1> %59, <256 x i1> %12)
  %64 = call <256 x i1> @llvm.hivm.por.z(<256 x i1> %62, <256 x i1> %63, <256 x i1> %12)
  %65 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %58, <64 x i32> %54, <256 x i1> %12)
  %66 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %53, <64 x i32> %55, <256 x i1> %12)
  %67 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %53, <64 x i32> %56, <256 x i1> %12)
  %68 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %66, <256 x i1> %65, <256 x i1> %12)
  %69 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %67, <256 x i1> %65, <256 x i1> %12)
  %70 = call <256 x i1> @llvm.hivm.por.z(<256 x i1> %68, <256 x i1> %69, <256 x i1> %12)
  %71 = call <256 x i1> @llvm.hivm.por.z(<256 x i1> %64, <256 x i1> %70, <256 x i1> %12)
  %72 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %57, <64 x i32> %23, <256 x i1> %71)
  %73 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %27, <64 x i32> %72, <256 x i1> %12)
  %74 = call <64 x i32> @llvm.hivm.vcmax.u.x.v64i32(<64 x i32> %73, <256 x i1> %12)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %74, ptr addrspace(6) %0, i32 0, i32 5, i32 0, <256 x i1> undef)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %40
  %75 = add i64 %9, 1
  br label %8, !llvm.loop !1

76:                                               ; preds = %8
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
