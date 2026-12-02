; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x half> @llvm.hivm.vdups.z.v128f16(half, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.pnot.z(<256 x i1>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v128f16(<128 x half>, <128 x half>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.s.z.v128f16(<128 x half>, <128 x half>, <256 x i1>)

declare <256 x i8> @llvm.hivm.vldsx1.v256i8(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16>, <128 x i16>)

declare <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vmul.s.x.v128bf16(<128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare void @llvm.hivm.vsstb.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, <256 x i1>)

define void @__pypto_vf__sparse_swa_vector_5(ptr addrspace(6) %0) #0 {
  %2 = getelementptr bfloat, ptr addrspace(6) %0, i64 35408
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %101, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %102

6:                                                ; preds = %3
  %7 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %8 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %9 = call <256 x i1> @llvm.hivm.pset.b16(i32 8)
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 7)
  %11 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 96)
  %12 = extractvalue { <256 x i1>, i32 } %11, 0
  %13 = extractvalue { <256 x i1>, i32 } %11, 1
  %14 = call <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16> %7, i16 15360, <256 x i1> %8)
  %15 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %7, i16 5, <256 x i1> %8)
  %16 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %7, i16 6, <256 x i1> %8)
  %17 = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xH3C04, <256 x i1> %8, i32 1)
  %18 = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xH3C01, <256 x i1> %8, i32 1)
  %19 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %7, i16 4, <256 x i1> %8)
  %20 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 15104, <256 x i1> %8, i32 1)
  %21 = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xH3C00, <256 x i1> %8, i32 1)
  %22 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %8, i32 1)
  %23 = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xH3C08, <256 x i1> %8, i32 1)
  %24 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %10, <256 x i1> %8)
  %25 = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xH3C7F, <256 x i1> %8, i32 1)
  %26 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 32704, <256 x i1> %8, i32 1)
  %27 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 127, <256 x i1> %8, i32 1)
  %28 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 128, <256 x i1> %8, i32 1)
  %29 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %9, <256 x i1> %8)
  %30 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %9, <256 x i1> %24, <256 x i1> %8)
  %31 = call <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16> %15, i16 15232, <256 x i1> %8)
  %32 = call <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16> %16, i16 15104, <256 x i1> %8)
  %33 = bitcast <128 x i16> %14 to <128 x half>
  %34 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %12, <256 x i1> %29, <256 x i1> %8)
  %35 = call <256 x i1> @llvm.hivm.pnot.z(<256 x i1> %12, <256 x i1> %8)
  %36 = call <128 x i16> @llvm.hivm.vadds.u.x.v128i16(<128 x i16> %19, i16 15360, <256 x i1> %8)
  %37 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v128f16(<128 x half> %33, <128 x half> %17, <256 x i1> %8)
  %38 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %32, <128 x i16> %31, <256 x i1> %37)
  %39 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v128f16(<128 x half> %33, <128 x half> %18, <256 x i1> %8)
  %40 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %20, <128 x i16> %38, <256 x i1> %39)
  %41 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v128f16(<128 x half> %33, <128 x half> %21, <256 x i1> %8)
  %42 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %22, <128 x i16> %40, <256 x i1> %41)
  %43 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v128f16(<128 x half> %33, <128 x half> %23, <256 x i1> %8)
  %44 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %42, <128 x i16> %36, <256 x i1> %43)
  %45 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v128f16(<128 x half> %33, <128 x half> %25, <256 x i1> %8)
  %46 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %26, <128 x i16> %44, <256 x i1> %45)
  br label %47

47:                                               ; preds = %98, %6
  %48 = phi i16 [ %99, %98 ], [ 0, %6 ]
  %49 = icmp slt i16 %48, 64
  br i1 %49, label %50, label %100

50:                                               ; preds = %47
  %51 = sext i16 %48 to i64
  %52 = mul i64 %51, 544
  %53 = mul i64 %51, 272
  %54 = add i64 %53, 256
  %55 = mul i64 %51, 16
  br label %56

56:                                               ; preds = %59, %50
  %57 = phi i16 [ %97, %59 ], [ 0, %50 ]
  %58 = icmp slt i16 %57, 4
  br i1 %58, label %59, label %98

59:                                               ; preds = %56
  %60 = sext i16 %57 to i64
  %61 = mul i64 %60, 128
  %62 = add i64 %52, %61
  %63 = mul i64 %60, 4
  %64 = add i64 %54, %63
  %65 = add i64 %64, 1
  %66 = add i64 %64, 2
  %67 = getelementptr i8, ptr addrspace(6) %0, i64 %62
  %68 = call <256 x i8> @llvm.hivm.vldsx1.v256i8(ptr addrspace(6) %67, i32 0, i32 13, i32 0)
  %69 = mul i64 %64, 2
  %70 = getelementptr i8, ptr addrspace(6) %0, i64 %69
  %71 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %70, i32 0, i32 2, i32 0)
  %72 = mul i64 %65, 2
  %73 = getelementptr i8, ptr addrspace(6) %0, i64 %72
  %74 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %73, i32 0, i32 2, i32 0)
  %75 = add i64 %64, 3
  %76 = mul i64 %66, 2
  %77 = getelementptr i8, ptr addrspace(6) %0, i64 %76
  %78 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %77, i32 0, i32 2, i32 0)
  %79 = mul i64 %75, 2
  %80 = getelementptr i8, ptr addrspace(6) %0, i64 %79
  %81 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %80, i32 0, i32 2, i32 0)
  %82 = mul i64 %60, 8192
  %83 = add i64 %55, %82
  %84 = getelementptr bfloat, ptr addrspace(6) %2, i64 %83
  %85 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %74, <128 x i16> %71, <256 x i1> %30)
  %86 = bitcast <256 x i8> %68 to <128 x i16>
  %87 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %86, <128 x i16> %27, <256 x i1> %8)
  %88 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %86, <128 x i16> %28, <256 x i1> %8)
  %89 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %78, <128 x i16> %85, <256 x i1> %34)
  %90 = call <128 x i16> @llvm.hivm.vshls.u.x.v128i16(<128 x i16> %88, i16 8, <256 x i1> %8)
  %91 = call <128 x i16> @llvm.hivm.vselr.v128i16(<128 x i16> %46, <128 x i16> %87)
  %92 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %91, <128 x i16> %90, <256 x i1> %8)
  %93 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %81, <128 x i16> %89, <256 x i1> %35)
  %94 = bitcast <128 x i16> %92 to <128 x bfloat>
  %95 = bitcast <128 x i16> %93 to <128 x bfloat>
  %96 = call <128 x bfloat> @llvm.hivm.vmul.s.x.v128bf16(<128 x bfloat> %94, <128 x bfloat> %95, <256 x i1> %8)
  call void @llvm.hivm.vsstb.v128bf16(<128 x bfloat> %96, ptr addrspace(6) %84, i32 4194304, i32 0, <256 x i1> %8)
  %97 = add i16 %57, 1
  br label %56

98:                                               ; preds = %56
  %99 = add i16 %48, 1
  br label %47

100:                                              ; preds = %47
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %100
  %101 = add i64 %4, 1
  br label %3, !llvm.loop !1

102:                                              ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
